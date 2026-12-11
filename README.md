# Filtrado de SMS no deseados con BiGRU vs. TF-IDF + regresión logística

Proyecto final de **Redes Neuronales y Aprendizaje Profundo** (Ing. en IA, UPIIT–IPN, 2026).

**Pregunta:** con unos 3 600 mensajes de entrenamiento, ¿una GRU bidireccional mejora en al menos 0.01 el
PR-AUC de prueba respecto de TF-IDF + regresión logística, con una diferencia mayor que la variabilidad entre
semillas?

**Respuesta corta:** no. La BiGRU obtiene 0.987 ± 0.004 contra 0.983 de la línea base; el IC bootstrap 95 % de la
diferencia es [−0.007, 0.016]. La BiGRU sí detecta más spam (exhaustividad 0.94 vs. 0.91) con el umbral de
validación. Detalles en `paper/articulo.pdf`.

## Instalación (entorno limpio)

```bash
git clone https://github.com/Fanny0504/sms-spam-gru.git
cd sms-spam-gru
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Probado con Python 3.10–3.13, PyTorch 2.x y scikit-learn 1.3+. No requiere GPU.

En **Google Colab**: abre una celda y ejecuta
`!git clone https://github.com/Fanny0504/sms-spam-gru.git && cd sms-spam-gru && pip install -r requirements.txt && python run_experiments.py`.

## Reproducir todo

```bash
python src/data.py          # descarga (verifica SHA-256), deduplica y crea las particiones
python run_experiments.py   # ajuste, tabla principal, ablaciones, figuras (~45 min en CPU de 2 núcleos)
```

O por etapas: `python run_experiments.py --stage tune|main|ablation|errors`.

| Etapa | Qué hace | Conjunto que usa | Salida |
|---|---|---|---|
| `tune` | rejilla de hiperparámetros (semilla 0) | validación | `results/tuning_val.csv`, `results/best_config.json` |
| `main` | 5 semillas × 2 modelos; **única** evaluación en prueba | prueba | `results/main_table.csv`, `results/main_test_per_seed.csv`, `models/` |
| `ablation` | arquitectura, tamaño de datos, fuga por duplicados | validación | `results/ablation_*.csv` |
| `errors` | figuras, tablas LaTeX, errores, bootstrap | lee predicciones guardadas | `results/figures/`, `results/tables/`, `results/errores_prueba_seed0.csv` |

## Demostración

```bash
pip install gradio
python app.py                                   # interfaz web en http://127.0.0.1:7860
python app.py --cli "WINNER!! Claim your £900 prize, call 09061701461"
```

## Estructura

```
src/data.py        descarga, deduplicación, partición 70/15/15 estratificada (semilla 42), chequeo de fuga
src/text.py        tokenizador (<num>, <url>) y vocabulario construido SOLO con entrenamiento
src/models.py      BiGRU, GRU, promedio de embeddings, línea base TF-IDF + RL
src/train.py       entrenamiento con paro temprano por PR-AUC de validación, umbral elegido en validación
run_experiments.py todas las etapas
figures.py         figuras (legibles en escala de grises), tablas LaTeX, análisis de errores, bootstrap
app.py             demostración (Gradio o línea de comandos)
paper/             artículo LNCS (articulo.tex, referencias.bib)
models/            BiGRU (semilla 0) y línea base entrenadas (2.5 MB en total)
```

## Medidas contra la fuga de información

1. Se eliminan los 415 mensajes repetidos (texto en minúsculas y espacios colapsados) **antes** de partir.
   `src/data.py` imprime cuántos textos de validación/prueba aparecen en entrenamiento (debe ser 0).
2. Vocabulario, TF-IDF y peso de clase se ajustan sólo con entrenamiento; el umbral, sólo con validación.
3. La prueba se evalúa una vez, en la etapa `main`, con la configuración elegida en `tune`.
4. Las ablaciones se reportan en validación.

## Datos y licencia

UCI SMS Spam Collection v.1 (Almeida, Gómez Hidalgo y Yamakami, 2011), 5 574 mensajes. Distribución libre para
investigación citando a los autores: <https://archive.ics.uci.edu/dataset/228/sms+spam+collection>.
El script descarga una copia idéntica alojada en GitHub y verifica su SHA-256.

## Semillas

Partición: 42 (fija). Entrenamiento: 0, 1, 2, 3, 4. `set_seed` fija `random`, `numpy` y `torch` y activa
algoritmos deterministas. En la misma máquina y con las mismas versiones los resultados se repiten. En otra máquina
la línea base (determinista) da exactamente lo mismo, pero la BiGRU puede variar dentro de su desviación entre semillas
y el ajuste puede elegir otra configuración, porque las 12 quedan prácticamente empatadas. En una réplica en Google
Colab (PyTorch 2.14, CPU) se eligió 32 unidades y dropout 0.5 en lugar de 128 y 0.3; la BiGRU obtuvo PR-AUC de prueba
0.985 ± 0.003 (contra 0.987 ± 0.004 aquí), la línea base 0.9825 en ambas, y el IC 95 % de la diferencia fue
[−0.007, 0.014]: las conclusiones no cambian.
