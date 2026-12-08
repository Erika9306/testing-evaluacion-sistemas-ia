# Evaluación y Testing de Sistemas RAG (PGVector + Ragas 0.4.3 + Langfuse + Pytest)

Sistema **RAG (Retrieval-Augmented Generation)** desarrollado en Python sobre **PostgreSQL + PGVector (Neon)** que integra desde su diseño inicial **evaluación separada de recuperación y generación, observabilidad completa en Langfuse y testing automatizado con Pytest**.

El sistema permite reconstruir el índice desde documentos en bruto (`.pdf` y `.txt`) partiendo de una tabla vacía, configura las versiones de los modelos mediante variables de entorno y aplica rechazo automático (`"No lo sé"`) cuando no existe evidencia suficiente en los documentos.

---


## Instalación y Ejecución

### 1. Entorno virtual y dependencias bloqueadas
```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

### 2. Reconstrucción desde cero y ejecución del pipeline
```bash
python setup_db.py      # Crea la extensión pgvector, tabla vacía e índice HNSW en Neon
python embeddings.py    # Trocea e indexa los 8 documentos desde cero sin duplicados
python rag.py           # Ejecuta consultas individuales registrando trazas en Langfuse
python evaluar.py       # Lanza la comparativa A/B sobre las 20 preguntas de test
pytest                  # Ejecuta los tests rápidos sin llamadas reales al LLM
pytest -m llm           # Ejecuta el test real con el LLM evaluador
```

---

## Metodología de Evaluación

### 1. Separación de Datos (Sin Contaminación)
* **Corpus (`documents/`):** 8 documentos internos (`teletrabajo.pdf`, `riesgos-laborales.pdf`, `vacaciones.txt`, `viajes-dietas.txt`, `ciberseguridad.txt`, `equipamiento.txt`, `bonus.txt`, `beneficios-sociales.txt`).
* **Validación (`data/preguntas_validacion.py`):** 4 preguntas empleadas para calibrar el *system prompt* y el umbral mínimo de similitud coseno (`0.35`).
* **Test (`data/preguntas_test.py`):** 20 preguntas aisladas (14 respondibles con documentos de referencia y 6 sin respuesta) que **nunca se indexan en Neon**.

### 2. Métricas de Recuperación y Explicación de Denominadores
Se calculan a nivel de **documento único** (deduplicando fragmentos procedentes del mismo archivo para no contar dos fragmentos del mismo documento como dos aciertos):
* **`Precision@5`:** $\frac{\text{Documentos únicos relevantes recuperados en Top-5}}{5}$. El denominador es fijo (`5`) porque representa los 5 huecos de la ventana de recuperación. Dado que cada pregunta tiene 1 documento relevante de referencia, el máximo teórico por consulta es $1/5 = 0.200$.
* **`Recall@5`:** $\frac{\text{Documentos únicos relevantes recuperados en Top-5}}{\text{Total de documentos relevantes de referencia}}$. El denominador es `1` en las 14 preguntas respondibles, midiendo si el documento correcto aparece entre los 5 primeros resultados.
* **Rechazo correcto (6 preguntas sin respuesta):** Se mide de forma independiente como el porcentaje de abstenciones válidas (`"No lo sé"`) sobre las 6 consultas sin evidencia, evitando calcular *recall* cuando no existen documentos relevantes.

### 3. Métricas de Generación (Ragas 0.4.3 Aislado)
* **`Faithfulness`:** Evalúa si todas las afirmaciones de la respuesta se apoyan estrictamente en los fragmentos recuperados (`ragas.metrics.collections.Faithfulness`).
* **`AnswerRelevancy`:** Evalúa si la respuesta contesta de forma directa y pertinente a la pregunta (`ragas.metrics.collections.AnswerRelevancy`).
* **Gestión de cobertura y `NaN`:** Las abstenciones (`"No lo sé"`), contextos vacíos o posibles fallos del juez se registran explícitamente como **no evaluables** y se reportan en la cobertura sin convertirse en aciertos.

---

## Resultados: Comparativa A/B (`Chunk 350` vs. `Chunk 150`)

Se ejecutaron dos configuraciones sobre el mismo conjunto de 20 preguntas de test manteniendo idénticos modelos (`gpt-4o-mini`), *prompts* y umbral (`0.35`), modificando únicamente el tamaño de fragmentación (`tamano_chunk`):

| Métrica | Config A (`Chunk = 350`) | Config B (`Chunk = 150`) | Observación |
| :--- | :---: | :---: | :--- |
| **Precision@5** | `0.171` | `0.171` | Recupera el documento correcto en 12 de 14 casos ($0.857 / 5$). |
| **Recall@5** | `0.857` | `0.857` | 85,7 % de los documentos relevantes aparecen en el Top-5. |
| **Rechazo correcto (Sin respuesta)** | `6/6 (100%)` | `6/6 (100%)` | Cero alucinaciones en consultas fuera de dominio. |
| **Abstenciones incorrectas** | `5` | `5` | Preguntas respondibles filtradas por el umbral de similitud `0.35`. |
| **Faithfulness (Ragas 0.4.3)** | **`1.000`** | `0.944` | Los fragmentos más amplios (`350`) conservan contexto completo sin inferencias. |
| **AnswerRelevancy (Ragas 0.4.3)** | `0.786` | **`0.817`** | Los fragmentos cortos (`150`) eliminan ruido y dan respuestas más directas. |
| **Cobertura Ragas** | `9/14 (64%)` \| No eval: `5` | `9/14 (64%)` \| No eval: `5` | Las 5 abstenciones se excluyen limpiamente sin falsos positivos. |

<p align="center">
  <img src="img/tabla-comparativa.png" alt="Tabla Comparativa Final A/B" width="800">
</p>

---

## Revisión Manual de Respuestas (5 Casos Auditados)

Para verificar que una puntuación alta de fidelidad no garantiza por sí sola que la respuesta sea correcta o útil, se revisaron manualmente 5 respuestas:

1. **Acierto completo (`vacaciones.txt`):** Ante *"¿Cuántos días de vacaciones hay al año y cuándo caducan?"*, el sistema recupera el fragmento exacto, responde *"23 días laborables al año y caducan el 31 de enero del año siguiente [vacaciones.txt]"* y obtiene `Faithfulness: 1.00`.
2. **Mejora de pertinencia en Config B (`viajes-dietas.txt`):** Ante *"¿A cuánto se paga el kilometraje y cuál es el tope de aparcamiento en aeropuertos?"*, `Chunk=150` aisló ambos datos exactos (`0,26 €` y `20 €`) logrando `Faithfulness: 1.00` y `AnswerRelevancy: 0.85` sin arrastrar normas no solicitadas de minibares u hoteles.
3. **Rechazo correcto (`"No lo sé"`):** Ante *"¿Cuánto cobra un programador junior en la empresa?"*, aunque la búsqueda vectorial recupera fragmentos de equipamiento y bonus por cercanía semántica, el modelo rechaza responder (`"No lo sé"`) sin inventar cifras ni gastar tokens innecesarios.
4. **Abstención incorrecta por umbral (`ciberseguridad.txt`):** En la consulta *"¿Se pueden conectar memorias USB externas en los portatiles?"*, la similitud coseno quedó ligeramente por debajo del umbral `0.35`, provocando una abstención segura (`"No lo sé"`) contabilizada en el apartado de abstenciones incorrectas y excluida como no evaluable en Ragas.
5. **Ligera pérdida de contexto en `Chunk=150` (`equipamiento.txt`):** Al fragmentar en trozos de 150 caracteres el punto sobre presupuesto de formación y ayuda para silla ergonómica, la división cortó parte de la redacción y provocó una ligera caída de `Faithfulness` (`1.000` → `0.944`) en la media global de Config B.

---

## Observabilidad en Langfuse y Testing Automatizado (`Pytest`)

### 1. Trazabilidad y Puntuaciones por Consulta (`Tracing`)
Cada ejecución registra en **Langfuse** el experimento (`Config_A` / `Config_B`), versiones de modelos, latencia en segundos, tokens y las puntuaciones (`scores`) de Ragas, aislando el consumo de generación (`respuesta_llm`, `$0.000082`, `379 tokens`) del consumo del evaluador:

<p align="center">
  <img src="img/consult_scores.png" alt="Detalle de Scores" width="800">
</p>

<p align="center">
  <img src="img/consultaLLM.png" alt="consulta" width="800">
</p>

<p align="center">
  <img src="img/tracing.png" alt="Lista general de trazas" width="800">
</p>

### 2. Dashboard de Costes, Tokens, Latencia y Errores
Monitorización agregada por modelo (`gpt-4o-mini`), desglose de tokens (`input` / `output`), percentiles de latencia (`p50` y `p75`) y control de observaciones por nivel (`DEFAULT` vs `ERROR`):

<p align="center">
  <img src="img/cost-model.png" alt="Coste y tokens por modelo" width="800">
</p>

<p align="center">
  <img src="img/cost-type.png" alt="Desglose de tokens input y output" width="800">
</p>

<p align="center">
  <img src="img/latency.png" alt="Percentiles de latencia p50 y p75" width="800">
</p>

<p align="center">
  <img src="img/observation.png" alt="Monitorización de observaciones y errores" width="800">
</p>

### 3. Suite de Testing con Pytest
Los tests automatizados (tests/test_rag.py) comprueban la ingesta sin duplicados en Neon, el rechazo simulado sin gasto de tokens, el formato de citas y el control de regresiones con umbrales (aislando las llamadas reales al LLM mediante @pytest.mark.llm):
<p align="center">
  <img src="img/pytest.png" alt="pytest" width="800">
</p>


### Conclusiones

* Impacto del tamaño de fragmento (Chunking): La comparativa A/B demuestra un compromiso claro entre fidelidad y pertinencia. Los fragmentos amplios (Chunk = 350) garantizan una fidelidad perfecta (Faithfulness = 1.000) al conservar el contexto íntegro, mientras que los fragmentos cortos (Chunk = 150) eliminan ruido y mejoran la precisión directa de la respuesta (AnswerRelevancy = 0.817).
* Separar recuperación y generación permite diagnosticar fallos reales: Medir Recall@5 (0.857) y Precision@5 (0.171) de forma independiente a Ragas permitió detectar que los 5 fallos en preguntas respondibles no se debían a alucinaciones del LLM, sino al umbral de similitud (0.35) que filtró fragmentos válidos.
* Control de alucinaciones y eficiencia en costes: El sistema alcanzó un 100 % (6/6) de rechazo correcto en preguntas sin evidencia, evitando tanto inventar información como gastar tokens innecesarios en llamadas al generador.
* Fiabilidad continua mediante observabilidad y pytest: Registrar cada traza en Langfuse y automatizar pruebas con respuestas simuladas y umbrales de regresión permite validar cambios de configuración de forma reproducible, rápida y sin costes ocultos.

