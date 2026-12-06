# Declaración de contribuciones

Proyecto: Filtrado de SMS no deseados con BiGRU — Redes Neuronales y Aprendizaje Profundo, UPIIT–IPN.

> **Para el equipo:** este reparto es una propuesta. Ajústenlo a lo que cada quien hizo de verdad y
> reescríbanlo con sus palabras (media página). Los dos deben poder responder preguntas técnicas sobre todo el
> proyecto (criterio E8), no sólo sobre su parte.

**Estefanny Sanluis Carcaño.** Definición del problema y la hipótesis; datos, deduplicación y partición
(`src/data.py`); medidas contra la fuga y experimento de fuga por duplicados; modelo propuesto BiGRU y selección
de hiperparámetros (`src/models.py`, `src/train.py`). Redacción de introducción, metodología y datos del
artículo. Expone: problema, datos, fuga, arquitectura y protocolo (diapositivas 1–7).

**Kristopher Kurt Morales Noyola.** Línea base TF-IDF + regresión logística; ablaciones de arquitectura y
tamaño de datos; análisis de errores, figuras y bootstrap (`figures.py`); demostración (`app.py`); README y
prueba de reproducción en un entorno limpio. Redacción de trabajos relacionados, resultados, discusión y
conclusiones. Expone: resultados, ablaciones, errores, limitaciones, demostración y conclusiones
(diapositivas 8–13).

Ambos revisaron el artículo completo y la bitácora de uso de IA.
