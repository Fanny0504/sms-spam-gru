# Bitácora de uso de inteligencia artificial generativa

Proyecto: Filtrado de SMS no deseados con BiGRU — Redes Neuronales y Aprendizaje Profundo, UPIIT–IPN.

> **Para el equipo:** las entradas 1–8 describen lo que se hizo con el asistente el 5 de diciembre de 2026.
> Revísenlas, corrijan lo que no sea exacto y **completen la columna (f)** con las verificaciones que ustedes
> hagan. Cada vez que vuelvan a usar IA, agreguen una fila. El documento del curso exige que la bitácora sea del
> equipo y que puedan explicar todo el contenido entregado.

| # | (a) Herramienta / modelo | (b) Fecha y responsable | (c) Actividad | (d) Instrucción (resumida) | (e) Resultado | (f) Cómo se verificó | (g) Qué se aceptó, modificó o descartó |
|---|---|---|---|---|---|---|---|
| 1 | Claude (Anthropic), modelo Claude Opus 5.5, app claude.ai | 05/12/2026 — E. Sanluis | Planeación | Se compartió el PDF del proyecto y se pidió ayuda para hacerlo completo. | Propuesta de tema (UCI SMS Spam, GRU vs. TF-IDF + RL, PR-AUC) y plan de trabajo. | Se contrastó con la Tabla 1 y los requisitos R1–R8 del documento del curso. | Se aceptó el tema. |
| 2 | Claude Opus 5.5 | 05/12/2026 — E. Sanluis | Código | Escribir el código: descarga, deduplicación, partición, modelos, entrenamiento, ablaciones, figuras y demo. | `src/`, `run_experiments.py`, `figures.py`, `app.py`. | El asistente ejecutó el código y comprobó: 0 textos repetidos entre particiones, la red sobreajusta un lote de 64 ejemplos (pérdida ≈ 0). **Pendiente del equipo:** reproducir en un Colab limpio y leer cada archivo. | Aceptado; pendiente de revisión del equipo. |
| 3 | Claude Opus 5.5 | 05/12/2026 — E. Sanluis | Experimentos | Correr ajuste de hiperparámetros, 5 semillas, ablaciones. | `results/` (tablas, CSV por semilla, figuras). | Las cifras del artículo se generan desde los CSV (`results/tables/*.tex`). **Pendiente:** comparar con su propia ejecución. | Aceptado. |
| 4 | Claude Opus 5.5 | 05/12/2026 — E. Sanluis | Búsqueda bibliográfica | Encontrar y verificar trabajos relacionados sobre detección de spam en SMS. | 16 referencias en `paper/referencias.bib`. | El asistente verificó autores, revista, volumen, páginas y DOI en dblp, DOAJ, Crossref y páginas de las editoriales. **Pendiente:** abrir cada DOI y comprobar las cifras citadas (97.6 %, 99.44 %, 98.37 %, 98.92 %). | Aceptado; pendiente de verificación por el equipo. |
| 5 | Claude Opus 5.5 | 05/12/2026 — E. Sanluis | Redacción | Redactar el artículo en formato LNCS en español. | `paper/articulo.tex`. | **Pendiente:** compilar en Overleaf con la plantilla oficial, leer completo, ajustar redacción propia. | Borrador; el equipo debe revisarlo y reescribir lo necesario. |
| 6 | Claude Opus 5.5 | 05/12/2026 — E. Sanluis | Figuras | Generar figuras legibles en escala de grises. | `results/figures/*.pdf` | Revisión visual. | Aceptado. |
| 7 | Claude Opus 5.5 | 05/12/2026 — E. Sanluis | Presentación | Diapositivas para 12 minutos siguiendo E1–E8. | Presentación en Claude (exportable a PDF). | **Pendiente:** ensayar con cronómetro. | Borrador. |
| 8 | Claude Opus 5.5 | 05/12/2026 — E. Sanluis | Documentación | README, esta plantilla de bitácora y la de contribuciones. | `README.md`, `docs/` | Lectura del equipo. | Aceptado. |
| 9 | | | | | | | |
