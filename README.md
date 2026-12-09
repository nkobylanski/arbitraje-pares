# Arbitraje estadístico en pares de acciones con aprendizaje automático

Proyecto de la asignatura **Aprendizaje Automático** (Grado en Ingeniería Matemática, UFV).
Autores: José Luis Calle Ortiz y Nicolás Kobylanski Schroder.

**Pregunta de investigación:** ¿puede un modelo de aprendizaje automático identificar
qué desviaciones de un par de acciones van a revertir con beneficio una vez descontados
los costes de transacción?

El flujo completo es el siguiente:

1. Se agrupan las acciones del S&P 500 con *k-means* sobre sus rendimientos.
2. Se eligen los pares de mayor correlación dentro de cada grupo.
3. Se construye el diferencial de cada par con una regresión lineal.
4. Se detectan las desviaciones con |z| ≥ umbral.
5. Cada desviación se etiqueta según si revierte con beneficio neto.
6. Se entrena una regresión logística y un *random forest* para decidir en qué desviaciones operar.

La memoria completa está en [`memoria/articulo.pdf`](memoria/articulo.pdf).

## Estructura

```
├── data/                    # aquí va all_stocks_5yr.csv (no se sube al repositorio)
├── src/
│   ├── config.py            # fechas, umbrales, rejillas e hiperparámetros
│   ├── datos.py             # carga, limpieza de precios y matriz de cierres
│   ├── eda.py               # estadísticas descriptivas
│   ├── pares.py             # k-means, selección de pares, regresión, cointegración y vida media
│   ├── variables.py         # z-score, variables, simulación de operaciones y etiquetas
│   ├── modelos.py           # clasificadores, métricas, bootstrap, walk-forward e Isolation Forest
│   ├── graficas.py          # figuras de la memoria
│   └── pipeline.py          # ejecuta todo de principio a fin
├── tests/test_proyecto.py   # 12 pruebas automáticas (pytest)
├── reports/                 # resultados generados: tablas, figuras, modelos y metricas.json
└── memoria/                 # artículo en LaTeX (articulo.tex y articulo.pdf)
```

## Instalación

Hace falta Python 3.10 o posterior.

```bash
pip install -r requirements.txt
```

**Datos:** descarga `all_stocks_5yr.csv` del conjunto
[S&P 500 stock data](https://www.kaggle.com/datasets/camnugent/sandp500) (Cam Nugent, licencia CC0)
y colócalo en `data/all_stocks_5yr.csv`. Debe tener 619.040 filas.

Si no tienes cuenta de Kaggle, hay una copia idéntica en el repositorio público de Plotly:

```bash
curl -L -o data/all_stocks_5yr.csv https://raw.githubusercontent.com/plotly/datasets/master/all_stocks_5yr.csv
```

## Ejecución

```bash
python -m src.pipeline      # todo el experimento (unos 4-5 minutos en un portátil)
python -m pytest -q         # pruebas automáticas (unos segundos; no necesitan el CSV)
```

El pipeline muestra el progreso por pantalla y guarda en `reports/`:

| Archivo | Contenido |
|---|---|
| `metricas.json` | Resumen de todo: datos, preprocesado, pares, configuración elegida y resultados |
| `tablas/pares_inicial.csv`, `pares_final.csv` | Pares con su correlación, α, β, p-valor de cointegración y vida media |
| `tablas/validacion_referencia.csv` | Referencia (operar todas) en 2016 para cada configuración de operación |
| `tablas/validacion_modelos.csv` | Las 672 combinaciones evaluadas con *walk-forward* dentro de 2016 |
| `tablas/eventos_entrenamiento.csv`, `eventos_prueba.csv` | Cada desviación con sus variables, su resultado y su etiqueta |
| `tablas/resultados_prueba.csv` | Evaluación final en 2017-2018 con intervalos bootstrap |
| `tablas/sensibilidad_costes.csv`, `robustez.csv` | Costes de 10/20/30 pb, β móvil, sin excluir saltos e Isolation Forest |
| `figuras/*.png` | Figuras de la memoria |
| `modelos/*.joblib` | Clasificadores entrenados (se cargan con `joblib.load`) |

## Diseño experimental

Los periodos no se mezclan, para que no se filtre información del futuro:

| Periodo | Uso |
|---|---|
| 8/2/2013 – 31/12/2015 | Selección de pares y estimación de α y β |
| 2016 | Entrenamiento de los clasificadores y validación *walk-forward* (trimestral, ventana creciente) |
| 1/1/2017 – 7/2/2018 | Prueba final: se evalúa **una sola vez** con la configuración elegida |

Además:

- Las variables usan ventanas que terminan el día del evento.
- Solo se admite un evento si todo su horizonte cabe dentro de su periodo. Así las etiquetas de 2016 nunca ven precios de 2017, y hay una prueba automática que lo comprueba.
- En la validación, cada modelo solo se entrena con operaciones ya cerradas antes del trimestre que se valida.

El objetivo que se considera cumplido es una mejora de precisión de al menos 5 puntos porcentuales sobre operar todas las desviaciones, con un rendimiento neto medio positivo.

Todo lo aleatorio usa la semilla 42, así que el resultado es reproducible.

## Aviso y disclaimer por uso de inteligencia artificial

Se ha utilizado el modelo **Claude-Opus-5.5** como ayuda externa para construir partes del código.
Es un trabajo académico. No es una recomendación de inversión.
