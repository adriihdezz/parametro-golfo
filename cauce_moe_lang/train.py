"""Entrena Cauce MoE Lang con NorMuon V5 y ponderacion por idioma en MiniGolfo."""
import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from huggingface_hub import hf_hub_download
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.parallel import DistributedDataParallel
from transformers import PreTrainedTokenizerFast

from modeling_cauce_moe_lang import CauceMoELangConfig, CauceMoELangLM
from optim import NorMuonV5MoE

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
DATA = "rubenfb23/parametro-golfo-train"
REV = "afaac338583a34e7437504a26f2bfb12f7424285"
T = 1000


def plan(batch=40, world=1):
    if batch < 1 or 500_000 % batch or world < 1 or batch % world:
        raise ValueError("--lote debe dividir 500.000 y ser multiplo del numero de GPU")
    steps = 500_000 // batch
    if steps % 20:
        raise ValueError("Se necesitan pasos multiplos de 20 para los cinco cortes exactos")
    return batch, steps, {steps * p // 100: p for p in (10, 25, 50, 75, 100)}


def microbatch(batch, world, micro):
    local = batch // world
    if micro is None:
        return max(n for n in range(1, min(local, 20) + 1) if local % n == 0)
    if micro < 1 or local % micro:
        raise ValueError("--micro debe dividir el lote local")
    return micro


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(count):
    p = hf_hub_download(DATA, "data/train-00000-of-00004.parquet", repo_type="dataset", revision=REV)
    if digest(p) != "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766":
        raise ValueError("Parquet incorrecto")
    batch = next(pq.ParquetFile(p).iter_batches(batch_size=count, columns=["tokens", "lang"]))
    toks = torch.from_numpy(batch.column(0).flatten().to_numpy().reshape(count, T + 1).astype("int32"))
    lang_map = {"es": 0, "ca": 1, "gl": 2, "eu": 3}
    lang_ids = torch.tensor([lang_map[lang] for lang in batch.column(1).to_pylist()], dtype=torch.uint8)
    return toks, lang_ids


def step_row_weights(lang_ids, step, steps, lang_weights, ramp_start, ramp_end):
    prog = step / max(steps, 1)
    if prog <= ramp_start:
        alpha = 0.0
    elif prog >= ramp_end:
        alpha = 1.0
    else:
        alpha = (prog - ramp_start) / max(ramp_end - ramp_start, 1e-6)
    targets = torch.tensor([
        1.0 + alpha * (lang_weights["es"] - 1.0),
        1.0 + alpha * (lang_weights["ca"] - 1.0),
        1.0 + alpha * (lang_weights["gl"] - 1.0),
        1.0 + alpha * (lang_weights["eu"] - 1.0),
    ], dtype=torch.float32)
    return targets[lang_ids.long()]


def param_counts(model):
    c = model.config
    total = sum(p.numel() for p in model.parameters())
    inactive_experts = c.num_experts - c.top_k
    inactive = sum(
        inactive_experts * 2 * c.hidden_size * c.expert_size
        for _ in model.layers
    )
    return total, total - inactive


def budget(model, opt, batch=40, micro=None):
    c = model.config
    n_total, n_active = param_counts(model)
    _, steps, _ = plan(batch, opt.world)
    microbatch(batch, opt.world, micro)
    tokens = batch * T * steps
    ptr_total = c.pointer_heads * c.pointer_dim
    d, layers = c.hidden_size, c.num_hidden_layers
    router = d * c.num_experts * layers
    pointer = d * (3 * ptr_total + c.pointer_heads + 1)
    lookup = model.tokens.weight.numel()
    if model.pairs is not None:
        lookup += model.pairs.weight.numel()
    ns, scalar = opt.costs()
    adam = sum(p.numel() for group in opt.adam.param_groups for p in group["params"])
    allowance = layers * (256 * d + 16 * (c.shared_size + c.top_k * c.expert_size)
                          + 32 * c.num_attention_heads * T + 256 * c.num_experts)
    allowance += 32 * (c.vocab_size + c.pointer_heads * T)
    parts = dict(
        modelo=6 * (n_active - lookup - router - pointer) * tokens,
        router=6 * router * tokens,
        puntero=6 * (pointer + T * ptr_total) * tokens,
        atencion=6 * (T + 1) * d * layers * tokens,
        flash_recomputacion=(T + 1) * d * layers * tokens,
        escalares_modelo=allowance * tokens,
        normuon_ns=ns * steps,
        normuon_escalares=scalar * steps,
        adamw_clip=(32 * adam + 8 * n_total) * opt.world * steps,
        ema=3 * (n_total + layers * c.num_experts) * steps,
        indices=(32 + 128 * layers * c.top_k) * tokens,
    )
    flops_6nd_activos = 6 * n_active * tokens
    flops_total = sum(parts.values())
    if max(flops_6nd_activos, flops_total) > 3 * 10**17 or tokens > 500_000_000:
        raise ValueError(f"Fuera del presupuesto de MiniGolfo con 6ND_act={flops_6nd_activos:.3e} y total={flops_total:.3e}")
    return dict(
        parametros=n_total, activos=n_active, tokens=tokens,
        flops_6nd_activos=flops_6nd_activos, flops=flops_total, desglose=parts,
    )


def make_cfg(net, opt, *, seed, batch_size, micro, steps, cuts, compile_attn, gamma, lang_weights, ramp_start, ramp_end):
    c = net.config
    return dict(
        arquitectura="cauce-moe-lang", semilla=seed, lote=batch_size, micro=micro, contexto=T, pasos=steps,
        compilar=compile_attn, gpus=opt.world, torch=str(torch.__version__),
        checkpoints={f"ck_{p:03d}": step for step, p in cuts.items()},
        capas=c.num_hidden_layers, ancho=c.hidden_size, cabezas=c.num_attention_heads, kv_cabezas=c.num_key_value_heads,
        canon_conv=c.canon_conv, xsa=c.xsa, gated=c.gated, value_residual=c.value_residual, unet_skips=c.unet_skips,
        shared_size=c.shared_size, num_experts=c.num_experts, top_k=c.top_k, expert_size=c.expert_size,
        pointer_heads=c.pointer_heads, pointer_dim=c.pointer_dim, pairs=c.pairs,
        aux_loss_coef=c.aux_loss_coef, z_loss_coef=c.z_loss_coef, router_gamma=gamma,
        pesos_idioma=lang_weights, rampa_inicio=ramp_start, rampa_fin=ramp_end,
        optimizador="normuon-v5-adamw", lr_muon=opt.lr_muon, wd_muon=opt.wd_muon,
        ns_trunk=opt.ns_trunk, ns_experts=opt.ns_experts, strength=opt.strength,
        beta2=opt.beta2, adapt=opt.adapt, grad_stats=opt.grad_stats, refine=opt.refine, grupo_qk=opt.qk_group,
        max_ratio=opt.max_ratio, dataset=DATA, revision_datos=REV,
        codigo={f: digest(Path(__file__).with_name(f)) for f in ("train.py", "modeling_cauce_moe_lang.py", "optim.py")},
        **budget(net, opt, batch_size, micro),
    )


def trim_log(path, step):
    """Descarta solo la cola no consolidada del registro."""
    if not path.exists():
        return
    with path.open("rb+") as f:
        while line := f.readline():
            pos = f.tell() - len(line)
            try:
                complete = line.endswith(b"\n") and json.loads(line)["paso"] <= step
            except (ValueError, KeyError, TypeError):
                if f.peek(1):
                    raise
                complete = False
            if not complete:
                f.truncate(pos)
                break


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare_output(out, cfg, start):
    out.mkdir(exist_ok=True, parents=True)
    recipe = out / "receta.json"
    if recipe.exists() and json.loads(recipe.read_text(encoding="utf-8")) != cfg:
        raise ValueError("La carpeta contiene otra receta. Usa otra salida o recupera el codigo original.")
    for pattern in ("ck_[0-9][0-9][0-9].tmp", "prueba_[0-9]*.tmp"):
        for path in out.glob(pattern):
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
    (out / "resume.tmp").unlink(missing_ok=True)
    trim_log(out / "log.jsonl", start)
    write_json(recipe, cfg)


def save_resume(out, state, tmp_dir=None):
    tmp = out / "resume.tmp"
    if tmp_dir is None:
        torch.save(state, tmp)
    else:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_dir) as stage:
            local = Path(stage) / "resume.pt"
            torch.save(state, local)
            shutil.copyfile(local, tmp)
    tmp.replace(out / "resume.pt")


def export(out, name, net, tok, ema):
    tmp = out / (name + ".tmp")
    net.save_pretrained(tmp, state_dict=ema)
    tok.save_pretrained(tmp)
    tmp.rename(out / name)
    print("checkpoint", name, flush=True)


def backward_step(forward, batch, batch_weights, micro, rank, world, device, bf16, aux_coef):
    chunks = batch[rank::world].split(micro)
    w_chunks = batch_weights[rank::world].split(micro)
    losses = torch.zeros(2, device=device)
    total_w = batch_weights.sum().clamp_min(1e-6).item()
    for j, (chunk, w_chunk) in enumerate(zip(chunks, w_chunks)):
        xy = chunk.to(device, dtype=torch.long, non_blocking=True)
        rw = w_chunk.to(device, dtype=torch.float32, non_blocking=True)
        defer = world > 1 and j + 1 < len(chunks)
        with forward.no_sync() if defer else contextlib.nullcontext():
            with torch.autocast(device.type, torch.bfloat16, enabled=bf16):
                result = forward(xy[:, :-1], targets=xy[:, 1:], return_aux=aux_coef > 0, row_weights=rw)
                nll, aux = result if aux_coef else (result, result.new_zeros(()))
            w_scale = rw.sum().item() / total_w
            t_scale = len(chunk) / len(batch)
            total = nll * w_scale + (aux_coef * aux) * t_scale
            (total * world).backward()
        losses[0].add_(nll.detach(), alpha=w_scale)
        losses[1].add_(aux.detach(), alpha=t_scale)
    return losses


def sync_router(net, world, gamma, log):
    if world > 1:
        for layer in net.layers:
            dist.all_reduce(layer.moe._load_counts)
    return net.update_router_bias(gamma, log=log)


def train(out, *, seed=101, batch_size=40, micro=None, stop=None, compile_attn=True, gamma=0.01,
          lang_weights=None, ramp_start=0.35, ramp_end=0.70, model_cfg=None, opt_cfg=None, plan_only=False, resume_every=1250, tmp_dir=None):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    _, steps, cuts = plan(batch_size, world)
    micro = microbatch(batch_size, world, micro)
    stop = steps if stop is None else stop
    if not 1 <= stop <= steps or resume_every < 1 or not 0 <= gamma < math.inf:
        raise ValueError("--hasta, --resume-every o --router-gamma invalido")
    lang_weights = lang_weights or {"es": 0.75, "ca": 1.50, "gl": 1.50, "eu": 1.50}
    config = CauceMoELangConfig(**(model_cfg or {}))
    options = dict(batch=batch_size, seed=seed, world=world, **(opt_cfg or {}))
    with torch.device("meta"):
        model = CauceMoELangLM(config)
        optimizer = NorMuonV5MoE(model, **options)
        cfg = make_cfg(model, optimizer, seed=seed, batch_size=batch_size, micro=micro, steps=steps,
                       cuts=cuts, compile_attn=compile_attn, gamma=gamma, lang_weights=lang_weights,
                       ramp_start=ramp_start, ramp_end=ramp_end)
    if plan_only:
        cfg.update(salida=str(out), hasta=stop, resume_every=resume_every)
        if int(os.environ.get("RANK", "0")) == 0:
            print(json.dumps(cfg, indent=2), flush=True)
        return cfg

    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    try:
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            run_training(out, config, options, cfg, cuts, stop, local, resume_every, tmp_dir)
    finally:
        if world > 1:
            dist.destroy_process_group()


def run_training(out, config, options, cfg, cuts, stop, local, resume_every, tmp_dir):
    world, steps, batch_size = cfg["gpus"], cfg["pasos"], cfg["lote"]
    rank = dist.get_rank() if world > 1 else 0
    device = torch.device("cuda", local)
    main_rank = rank == 0
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    cfg.update(gpu=torch.cuda.get_device_name(), precision="bf16" if bf16 else "fp32",
               sdpa=["flash", "efficient"])
    if digest(TOKENIZER) != "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55":
        raise ValueError("Tokenizador incorrecto")
    torch.manual_seed(cfg["semilla"])
    torch.set_float32_matmul_precision("highest")
    net = CauceMoELangLM(config).to(device).train()
    opt = NorMuonV5MoE(net, **options)
    resume, log = out / "resume.pt", out / "log.jsonl"
    start, elapsed, pending, ema = 0, 0., None, None
    if (out / "resumen.json").exists():
        raise FileExistsError("La ejecucion ya termino")
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        if saved["cfg"] != cfg:
            raise ValueError("Reanudacion incompatible. Revisa la receta y la revision del codigo.")
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        start, elapsed, pending = saved["step"], saved["elapsed"], saved["export"]
        if main_rank:
            ema = {k: v.to(device) for k, v in saved["ema"].items()}
        del saved
    if start > stop:
        raise ValueError("--hasta es anterior al paso guardado")
    if cfg["compilar"]:
        for layer in net.layers:
            layer.attn_sublayer = torch.compile(layer.attn_sublayer, dynamic=False)
    forward = DistributedDataParallel(net, device_ids=[local], broadcast_buffers=False) if world > 1 else net
    if main_rank:
        prepare_output(out, cfg, start)
        tok = PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER), bos_token="<bos>", eos_token="<eos>",
                                      clean_up_tokenization_spaces=False)
        params = list(net.state_dict().values())
        if ema is None:
            ema = {k: v.clone() for k, v in net.state_dict().items()}
        if pending and not (out / pending).exists():
            export(out, pending, net, tok, ema)
        print(json.dumps(cfg), flush=True)
    if world > 1:
        dist.barrier()
    data, lang_ids = rows(stop * batch_size) if start < stop else (None, None)
    t0 = time.monotonic() - elapsed
    with log.open("a", buffering=1, encoding="utf-8") if main_rank else contextlib.nullcontext() as stream:
        for i in range(start, stop):
            step = i + 1
            save = step % resume_every == 0 or step in cuts or step == stop
            logging = step <= 3 or step % 25 == 0 or save
            net.zero_grad(set_to_none=True)
            sl = slice(i * batch_size, step * batch_size)
            rw = step_row_weights(lang_ids[sl], step, steps, cfg["pesos_idioma"], cfg["rampa_inicio"], cfg["rampa_fin"])
            losses = backward_step(forward, data[sl], rw, cfg["micro"],
                                   rank, world, device, bf16, cfg["aux_loss_coef"])
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=logging)
            lr = opt.step(i, steps)
            gamma = cfg["router_gamma"] if step <= steps * 9 // 10 else 0.
            stats = sync_router(net, world, gamma, logging and main_rank)
            if main_rank:
                torch._foreach_lerp_(list(ema.values()), params, max(1.0 / step, .005))
            if logging:
                peak = torch.tensor(torch.cuda.max_memory_allocated(), device=device)
                if world > 1:
                    dist.all_reduce(losses)
                    dist.all_reduce(peak, op=dist.ReduceOp.MAX)
                if main_rank:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - t0
                    nll, aux = losses.tolist()
                    rec = dict(paso=step, tokens=step * batch_size * T, perdida=nll, perdida_aux=aux,
                               grad=grad.item(), lr=lr, segundos=elapsed, vram_gib=peak.item() / 2**30,
                               **stats)
                    print(json.dumps(rec, allow_nan=False), file=stream)
                    del rec["asignaciones_por_capa"]
                    print(json.dumps(rec, allow_nan=False), flush=True)
            if save:
                if main_rank:
                    name = f"ck_{cuts[step]:03d}" if step in cuts else None
                    if step == stop and name is None:
                        name = f"prueba_{step}"
                    save_resume(out, dict(cfg=cfg, step=step, elapsed=elapsed, model=net.state_dict(),
                                          ema=ema, opt=opt.state_dict(), export=name), tmp_dir)
                    if name:
                        export(out, name, net, tok, ema)
                if world > 1:
                    dist.barrier()
    if main_rank and stop == steps:
        peak = max(json.loads(line)["vram_gib"] for line in log.read_text(encoding="utf-8").splitlines())
        summary = dict(**cfg, segundos=elapsed, horas_gpu=elapsed * world / 3600,
                       tokens_por_s=round(cfg["tokens"] / elapsed), vram_max_gib=peak,
                       vram_max_gb=peak * 2**30 / 1e9)
        write_json(out / "resumen.json", summary)
        print(json.dumps(summary), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--lote", type=int, default=40)
    ap.add_argument("--micro", type=int)
    ap.add_argument("--hasta", type=int)
    ap.add_argument("--num-experts", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--expert-size", type=int, default=672)
    ap.add_argument("--shared-size", type=int, default=896)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--pointer-heads", type=int, default=4)
    ap.add_argument("--pointer-dim", type=int, default=32)
    ap.add_argument("--pairs", type=int, default=65536)
    ap.add_argument("--z-loss", type=float, default=0.0)
    ap.add_argument("--peso-es", type=float, default=0.75)
    ap.add_argument("--peso-coof", type=float, default=1.50)
    ap.add_argument("--rampa-inicio", type=float, default=0.35)
    ap.add_argument("--rampa-fin", type=float, default=0.70)
    ap.add_argument("--lr-muon", type=float, default=0.010)
    ap.add_argument("--wd-muon", type=float, default=0.02)
    ap.add_argument("--ns-trunk", type=int, default=5)
    ap.add_argument("--ns-experts", type=int, default=3)
    ap.add_argument("--strength", type=float, default=0.25)
    ap.add_argument("--beta2", type=float)
    ap.add_argument("--adapt", type=float, default=0.05)
    ap.add_argument("--router-gamma", type=float, default=0.01)
    ap.add_argument("--aux-loss", type=float, default=0.01)
    ap.add_argument("--sin-compilar", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--salida", type=Path)
    ap.add_argument("--refine", type=int, choices=(0, 1), default=0)
    ap.add_argument("--max-ratio", type=float, default=0.)
    ap.add_argument("--resume-every", type=int, default=1250)
    ap.add_argument("--tmp-dir", type=Path)
    args = ap.parse_args(argv)
    model_cfg = dict(
        num_experts=args.num_experts, top_k=args.top_k, expert_size=args.expert_size,
        shared_size=args.shared_size, num_key_value_heads=args.kv_heads,
        pointer_heads=args.pointer_heads, pointer_dim=args.pointer_dim,
        pairs=args.pairs,
        aux_loss_coef=args.aux_loss, z_loss_coef=args.z_loss,
    )
    opt_cfg = dict(
        lr_muon=args.lr_muon, wd_muon=args.wd_muon, ns_trunk=args.ns_trunk,
        ns_experts=args.ns_experts, strength=args.strength, beta2=args.beta2, adapt=args.adapt,
        refine=bool(args.refine), max_ratio=args.max_ratio,
    )
    lang_weights = {"es": args.peso_es, "ca": args.peso_coof, "gl": args.peso_coof, "eu": args.peso_coof}
    return train(
        args.salida or ROOT / f"resultados/cauce-moe-lang/s{args.semilla}",
        seed=args.semilla, batch_size=args.lote, micro=args.micro, stop=args.hasta,
        compile_attn=not args.sin_compilar, gamma=args.router_gamma,
        lang_weights=lang_weights, ramp_start=args.rampa_inicio, ramp_end=args.rampa_fin,
        model_cfg=model_cfg, opt_cfg=opt_cfg,
        plan_only=args.plan, resume_every=args.resume_every, tmp_dir=args.tmp_dir,
    )


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
