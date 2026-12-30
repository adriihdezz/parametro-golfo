# Cauce MoE Lang

Variante experimental de Minigolfo construida sobre `cauce-moe16-v5-bal-s101` (PR #108 de `@maarcoscuesta18`), que a su vez parte de Cauce Lexico (PR #48 de `@EduardGilM`) y GLM4 MoE (PR #96 de `@AlejandroLavandeira`).

## Cambios aplicados sobre PR #108

1. Ponderacion suavizada de la perdida por idioma usando la columna `lang` del corpus oficial (`es=0.68`, `ca=1.62`, `gl=1.62`, `eu=1.62`) para alinear el reparto de entrenamiento 70/10/10/10 con los pesos de evaluacion 40/20/20/20 sin modificar el orden ni las filas del dataset.
2. Aprovechamiento del presupuesto de FLOPs disponible aumentando `shared_size` de 768 a 896 y `expert_size` de 576 a 672 dentro del limite estricto de 3e17 FLOPs.
3. Doble tabla coprima de bigramas (`65521x32` y `65519x32`) para reducir colisiones de hash manteniendo la misma dimension de entrada, junto con `z_loss=1e-4` para estabilizar los logits de salida.

## Uso

Comprueba el presupuesto de FLOPs sin GPU.

```bash
python cauce_moe_lang/train.py --plan
```

Lanza el piloto de 50M tokens (`ck_010`, 1.250 pasos).

```bash
python cauce_moe_lang/train.py --micro 10 --hasta 1250 --salida resultados/cauce-moe-lang/s101
```

Reanuda la misma carpeta hasta completar los 500M tokens (12.500 pasos).

```bash
python cauce_moe_lang/train.py --micro 10 --salida resultados/cauce-moe-lang/s101
```
