# Declaración de contribuciones

Proyecto: Filtrado de SMS no deseados con BiGRU — Redes Neuronales y Aprendizaje Profundo, UPIIT–IPN.

> **Para el equipo:** repartan las tareas reales y reescriban este texto (media página). Cada integrante debe
> poder responder preguntas técnicas sobre todo el proyecto (criterio E8), no sólo sobre su parte.

**Estefanny Sanluis Carcaño.** Definición del problema y la hipótesis; datos, deduplicación y partición
(`src/data.py`); medidas contra la fuga; experimento de fuga por duplicados. Redacción de las secciones de
introducción y datos del artículo. Expone: problema, datos y fuga (diapositivas 1–5).

**Integrante 2.** Modelo propuesto BiGRU y ablaciones de arquitectura y tamaño de datos (`src/models.py`,
`src/train.py`); selección de hiperparámetros. Redacción de metodología y resultados. Expone: arquitectura,
protocolo y resultados (diapositivas 6–9).

**Integrante 3.** Línea base TF-IDF + regresión logística; análisis de errores, figuras y bootstrap
(`figures.py`); demostración (`app.py`); README y prueba de reproducción en un entorno limpio. Redacción de
trabajos relacionados, discusión y conclusiones. Expone: errores, limitaciones, demostración y conclusiones
(diapositivas 10–13).

Todos revisaron el artículo completo y la bitácora de uso de IA.
