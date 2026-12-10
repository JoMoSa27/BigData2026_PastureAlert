# 01 — Reflectancia e índices de vegetación (NDVI, NDMI)

> Autor: Alan (physics, mathematics) · Verificación científica
> Referencias principales: Bretas et al. (2021); Copernicus Sentinel-2 L2A Product Spec.

## 1. Punto de partida: qué es "reflectancia de superficie"

Sentinel-2 **L2A** entrega **reflectancia de superficie** (Bottom-of-Atmosphere
corregida atmosféricamente, BOA), no reflectancia aparente (TOA). Esto importa
porque:

- El NDVI y el NDMI solo son comparables entre fechas e imágenes si la señal
  está corregida de atmósfera (aerosoles, vapor de agua, efecto Rayleigh).
- L2A ya ha aplicado el *Sen2Cor*. Por tanto, **no se debe recalcular una
  corrección atmosférica** en el pipeline: se usa L2A tal cual, y se documenta.

Banda usada en L2A (resolución nativa):

| Banda | Nombre | λ (nm) | Resolución |
|---|---|---|---|
| B04 | Red | 665 | 10 m |
| B08 | NIR | 842 | 10 m |
| B11 | SWIR1 | 1610 | 20 m |
| B12 | SWIR2 | 2190 | 20 m |
| SCL | Scene Classification | — | 20 m |

## 2. NDVI: qué mide y por qué

NDVI = (NIR − Red) / (NIR + Red)

Fundamento físico:

- **Rojo (B04, ~665 nm)**: la clorofila absorbe fuertemente en el rojo para la
  fotosíntesis. Una hoja sana refleja poco en el rojo.
- **NIR (B08, ~842 nm)**: la estructura celular de la hoja (mesófilo, espacios
  de aire) dispersa el NIR; la hoja sana refleja mucho en el NIR.

Al combinar ambos, el NDVI aísla la "verdosidad" y la densidad de estructura
foliar. Se normaliza a [−1, 1] para que sea comparable entre escenas y sensores.

## 3. NDMI: qué mide y por qué

NDMI = (NIR − SWIR1) / (NIR + SWIR1)

Fundamento físico:

- **SWIR1 (B11, ~1610 nm)**: el agua líquida de las hojas absorbe fuertemente
  en el SWIR. Una hoja con más contenido de agua refleja menos en B11.
- El NIR sigue funcionando como referencia de estructura.

El NDMI por tanto es un proxy del **contenido de agua de la vegetación**
(no de la humedad del suelo, aunque correlaciona). Es el complemento natural
del NDVI: el NDVI dice "cuánta hoja", el NDMI dice "cuánta agua en esa hoja".

## 4. La limitación que hay que declarar: NDVI se satura

**Hecho empírico (Bretas et al., 2021)**: en pastos tropicales (Brachiaria
spp.), el NDVI correlaciona de forma fuerte y positiva con la biomasa aérea
verde (AGB), con *r* ≈ 0.52–0.84 según sitio y estación. Es decir: **sirve
como indicador general de verdosidad/biomasa verde**.

**Pero**: en doseles densos el NDVI **se satura**. Razonamiento físico:

1. Con mucha hoja apilada, la reflectancia en el rojo ya está en su mínimo
   (toda la luz roja es absorbida) y la del NIR en su máximo (toda dispersada).
2. Añadir más hojas ya no cambia la relación (NIR − Red)/(NIR + Red).
3. Por tanto, **el NDVI deja de ser sensible a incrementos de biomasa** una
   vez que el pasto alcanza cierta densidad.

Consecuencia directa para PastureAlert:

- **No se debe usar un umbral absoluto de NDVI para estimar biomasa seca**
  (kg MS/ha) en pasturas tropicales. La relación se satura.
- El NDVI **sí es válido** como indicador **relativo** de anomalía: comparar
  el NDVI actual del potrero con su propia distribución histórica (misma
  época del año) es robusto frente a la saturación, porque detecta cambios
  *dentro* del régimen saturado.
- Esta es la justificación científica del **umbral por percentil 20 por
  potrero** (§6) y del uso combinado con NDMI (§3).

## 5. Escala y píxeles mezclados

- Un píxel de B04/B08 es de **10 m × 10 m**; B11 es de **20 m × 20 m**.
- En el borde de un potrero, un píxel puede contener **pasto + suelo + árbol +
  camino**. Ese píxel mezcla contribuciones espectrales distintas y sesga la
  media del potrero.
- **Productos de ≥ 1 km (p. ej. MODIS, Sentinel-3) no pueden describir un
  potrero individual**: un potrero típico es de pocas hectáreas, y un píxel
  de 1 km² contiene decenas de potreros. La señal es un promedio inútil para
  alertar a nivel de potrero.
- Mitigación en PastureAlert:
  - Usar la resolución nativa de Sentinel-2 (10/20 m).
  - Enmascarar bordes (erosión de 1 píxel sobre el polígono del potrero)
    antes de calcular la media.
  - Enmascarar nubes y sombras con SCL (§6).

## 6. Máscara de nubes (SCL)

La banda SCL (Scene Classification Layer) de L2A clasifica cada píxel. Clases
que **deben enmascararse** antes de agregar a nivel de potrero:

| Valor SCL | Clase | ¿Enmascarar? |
|---|---|---|
| 0 | No data | Sí |
| 1 | Saturated / defective | Sí |
| 3 | Cloud shadows | **Sí** |
| 8 | Cloud medium probability | **Sí** |
| 9 | Cloud high probability | **Sí** |
| 10 | Thin cirrus | **Sí** |
| 11 | Snow / ice | Sí (si aplica) |

Si no se filtra la clase **3 (sombras)**, la media de NDVI del potrero se
subestima sistemáticamente (la sombra baja el NIR y sube el Red aparente).
Este es el error más común y debe quedar cubierto por un test
(`tests/test_scl.py`).

## 7. Cómo se traduce esto en tests (resumen)

| Principio físico | Test |
|---|---|
| NDVI ∈ [−1, 1] | `test_physics.py::test_ndvi_range` |
| Agua y suelo desnudo → NDVI bajo | `test_physics.py::test_low_ndvi_water_soil` |
| Seca < lluviosa en el mismo potrero | `test_physics.py::test_seasonality` |
| NDVI/NDMI = fórmulas exactas | `test_indices.py::test_ndvi_formula`, `test_ndmi_formula` |
| SCL filtra 3, 8, 9, 10 | `test_scl.py::test_scl_masks_required_classes` |

## 8. Referencias

- Bretas, I. L., et al. (2021). *Remote sensing applied to pasture monitoring
  in tropical regions.* (correlación NDVI–AGB en Brachiaria, r ≈ 0.52–0.84;
  discusión de saturación en doseles densos).
- Copernicus (2021). *Sentinel-2 Level-2A Product Specification Document*.
  Definición de BOA, bandas y SCL.
- Landis, J. R., & Koch, G. G. (1977). *The measurement of observer agreement
  for categorical data.* Biometrics. (interpretación del kappa, §4 del
  documento de estadística).
