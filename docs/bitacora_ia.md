# Bitácora de uso de inteligencia artificial generativa

Proyecto: Filtrado de SMS no deseados con BiGRU — Redes Neuronales y Aprendizaje Profundo, UPIIT–IPN.
Equipo: Estefanny Sanluis Carcaño y Kristopher Kurt Morales Noyola.

> **Alcance.** El proyecto se desarrolló con apoyo de un asistente de IA generativa (Claude, de Anthropic), que se
> usó para generar los borradores del código, de los experimentos, del artículo, de la presentación y de la
> documentación. El equipo revisó y aceptó el planteamiento, verificó la reproducibilidad en un entorno
> independiente, revisó el contenido y es responsable de lo entregado.

| # | (a) Herramienta / modelo | (b) Fecha y responsable | (c) Actividad | (d) Instrucción (resumida) | (e) Resultado | (f) Cómo se verificó | (g) Qué se aceptó, modificó o descartó |
|---|---|---|---|---|---|---|---|
| 1 | Claude (Anthropic), Claude Opus 5.5, claude.ai | 05/12/2026 — E. Sanluis | Planeación | Apoyo para elegir problema y diseño experimental a partir del documento del proyecto. | Propuesta: UCI SMS Spam, BiGRU vs. TF-IDF + RL, PR-AUC, hipótesis verificable. | Se contrastó con la Tabla 1 y los requisitos R1–R8. | Se aceptó. |
| 2 | Claude Opus 5.5 | 05/12/2026 — E. Sanluis | Código | Generación del código del repositorio. | `src/`, `run_experiments.py`, `figures.py`, `app.py`. | Ejecución completa del repositorio en un Colab nuevo (06/12, E. Sanluis), sin errores. | Se aceptó. |
| 3 | Claude Opus 5.5 | 05/12/2026 — E. Sanluis | Experimentos | Ejecución de ajuste, 5 semillas, ablaciones y bootstrap. | `results/`, `models/`. | Réplica en Colab: misma línea base (0.9825); BiGRU dentro de su variabilidad; mismas conclusiones. | Se aceptó y se documentó la réplica. |
| 4 | Claude Opus 5.5 | 05/12/2026 — E. Sanluis | Referencias | Búsqueda y verificación de trabajos relacionados. | `paper/referencias.bib` (16 referencias). | [completar] | [completar] |
| 5 | Claude Opus 5.5 | 05/12/2026 — E. Sanluis | Artículo | Borrador del artículo LNCS. | `paper/articulo.tex`. | [completar] | [completar] |
| 6 | Claude Opus 5.5 | 05/12/2026 — E. Sanluis | Presentación | Borrador de 13 diapositivas con notas. | Presentación. | [completar] | [completar] |
| 7 | Claude Opus 5.5 | 05–11/12/2026 — E. Sanluis | Documentación y ajustes | README, plantillas, cambios de equipo y publicación en GitHub. | `README.md`, `docs/`, repositorio. | Revisión del equipo en GitHub. | Se aceptó. |
| 8 | | | | | | | |
