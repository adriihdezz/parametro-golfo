# Cauce MoE Lang

Variante experimental de Minigolfo construida sobre `cauce-moe16-v5-bal-s101` (PR #108 de `@maarcoscuesta18`), que a su vez parte de Cauce Lexico (PR #48 de `@EduardGilM`) y GLM4 MoE (PR #96 de `@AlejandroLavandeira`).

## Cambios aplicados sobre PR #108

1. Convolucion causal `CanonConv` de ventana 4 (`canon_a` antes de la atencion y `canon_c` antes del MoE), reiniciada estrictamente en cada frontera `<eos>` para enriquecer el contexto local con coste despreciable en FLOPs.
2. Aprovechamiento del presupuesto de FLOPs disponible aumentando `shared_size` de 768 a 896 y `expert_size` de 576 a 672 dentro del limite estricto de 3e17 FLOPs.
3. Ponderacion progresiva de la perdida por idioma en rampa entre el 35 % y el 70 % del entrenamiento (`es=0.75`, `ca=1.50`, `gl=1.50`, `eu=1.50`), manteniendo pesos uniformes al inicio para preservar la transferencia entre lenguas.
