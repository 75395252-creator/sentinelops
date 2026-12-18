# SentinelOps AI — Detección autónoma de anomalías y auto‑mitigación de tráfico API

Aplicación con elementos inteligentes **desplegada en producción** y con **mantenimiento e integración continua automatizados (MLOps)**.

| Componente | Técnica | Rol |
|---|---|---|
| Detector | **Aprendizaje no supervisado**: Isolation Forest + PCA | Marca tráfico anómalo (ataques) sin usar etiquetas para entrenar |
| Mitigador | **Aprendizaje por refuerzo**: LinUCB (contextual bandit) | Elige la acción: `Allow`, `Rate-Limit 50%`, `CAPTCHA Challenge`, `Block IP` |
| Monitoreo | Evidently AI | Detecta *data drift* en el tráfico real vs. una ventana de referencia |
| Re‑entrenamiento | Optuna + GitHub Actions | Optimiza hiperparámetros y reentrena cuando hay drift |
| Registro de modelos | Hugging Face Hub | Versiona el modelo "champion" (bundle + metadata + model card + referencia de drift) |
| Feature Store | PostgreSQL (Supabase) / SQLite local | Almacena tráfico, predicciones y estado del agente RL |
| Servicio | FastAPI + Streamlit en Docker (Render) | API de inferencia y consola de operaciones |

![Live operations](docs/img/dashboard-live-operations.png)
![MLOps control plane](docs/img/dashboard-mlops.png)

---

## 1. Arquitectura

```mermaid
flowchart LR
    subgraph Render["Render (contenedor Docker)"]
        UI["Streamlit dashboard :$PORT"] -->|HTTP interno| API["FastAPI :8000"]
    end
    API -->|inserta eventos + estado RL| DB[(Supabase PostgreSQL)]
    API -->|descarga champion| HF[("Hugging Face Hub")]
    GH["GitHub Actions"] -->|lee tráfico| DB
    GH -->|promueve v(n+1)| HF
    GH -->|deploy hook| Render
    UI -. "Run drift audit" .-> API
    API -. "repository_dispatch" .-> GH
```

### Flujo de datos de una predicción
1. El cliente envía 6 *features* a `POST /predict` (`requests_per_min`, `avg_latency_ms`, `payload_size_bytes`, `error_4xx_5xx_ratio`, `unique_endpoints_count`, `user_agent_entropy`).
2. Se estandarizan y el Isolation Forest devuelve `is_anomaly` y `anomaly_score` (> 0 = anómalo).
3. El contexto (6 *features* escaladas + score) entra a LinUCB, que elige una acción.
4. Se calcula la recompensa, se actualiza el agente en línea y se guarda el evento en el Feature Store. El estado del agente se persiste en la base de datos cada 25 actualizaciones.

---

## 2. Modelo, datos y métricas

* **Dataset**: sintético (`src/data/seed_data.py`) con tres regímenes: `normal`, `ddos` (ataque) y `black_friday` (tráfico **legítimo** masivo, usado para provocar *drift*). Semilla inicial: 950 normales + 50 DDoS, mezclados.
* **Entrenamiento** (`src/pipelines/train.py`):
  1. Se separa un conjunto de prueba estratificado (20 %).
  2. **Optuna** (25 pruebas, TPE con semilla) optimiza `n_estimators`, `contamination` y `max_samples` con validación cruzada de 3 pliegues sobre **F1**.
  3. Las etiquetas (`ddos` = 1; `normal`/`black_friday` = 0) se usan **solo para validar y seleccionar**, nunca para ajustar el Isolation Forest.
  4. Se calienta el agente LinUCB offline con la recompensa del régimen real.
* **Métricas reportadas** (conjunto de prueba): precisión, recall, F1, tasa de falsos positivos (FPR). Silhouette y Davies‑Bouldin se informan solo como métricas **complementarias** no supervisadas (se calculan sobre las propias etiquetas del modelo y por sí solas serían circulares).
* **Honestidad de resultados**: los datos son sintéticos y los regímenes están muy separados, por lo que F1 ≈ 0.95–1.0 es esperable. El valor del proyecto está en el ciclo MLOps, no en el valor absoluto de la métrica.
* **Puerta champion/challenger**: el retador se promueve solo si `F1 ≥ 0.80` **y** `F1_retador ≥ F1_campeón`, ambos medidos sobre **el mismo** conjunto de prueba.

### Resultado verificado del ciclo completo (ejecución local)
| Paso | Resultado |
|---|---|
| Drift sobre datos sembrados | Sin drift |
| Ataque DDoS (40 eventos) | 40/40 detectados; los ataques **no** cuentan como drift |
| Black Friday con v1 | 38/80 marcados como anomalía (falsos positivos) + **drift confirmado (100 % de features)** |
| Reentrenamiento | Campeón v1: F1 0.59 → retador v2: F1 1.00, FPR 0.00 → **promovido** |
| Black Friday con v2 | 0/100 anomalías; drift 17 % (< umbral, **sin bucle de reentrenamiento**) |
| DDoS con v2 | 49/50 detectados → `Block IP` / `CAPTCHA` |
| Vuelta a tráfico normal | Nuevo drift legítimo detectado (comportamiento esperado) |

Los números exactos varían ligeramente entre ejecuciones porque los lotes simulados son aleatorios.

---

## 3. Estructura del repositorio

```
.
├── src/
│   ├── api/main.py              # FastAPI: /predict, /simulate, /drift-check, /reload-model, /model-info, /recent-logs, /health
│   ├── data/database.py         # Acceso al Feature Store (SQLite local / PostgreSQL), estado del agente RL
│   ├── data/seed_data.py        # Generador de tráfico sintético y siembra idempotente
│   ├── models/anomaly_detector.py  # Isolation Forest + PCA, métricas con y sin etiquetas
│   ├── models/rl_mitigator.py   # LinUCB (con serialización de estado)
│   └── pipelines/
│       ├── train.py             # Optuna, champion/challenger, promoción atómica a Hugging Face
│       └── drift_monitor.py     # Evidently, decisión de reentrenar, disparo de GitHub Actions
├── frontend/app.py              # Consola de operaciones (Streamlit)
├── tests/                       # 26 pruebas (modelo, RL, promoción, drift, API, pipeline, persistencia)
├── .github/workflows/
│   ├── ci-tests.yml             # CI: lint + tests + cobertura + build Docker
│   ├── drift-check.yml          # Auditoría de drift programada cada 6 h
│   └── ct-retrain.yml           # CT/CD: reentrenar, promover, redeploy
├── Dockerfile · start.sh · .dockerignore
├── requirements.txt · requirements-dev.txt · pytest.ini · ruff.toml
└── .env.example                 # Plantilla de variables (NUNCA subir .env)
```

---

## 4. Herramientas y plataformas necesarias

| Necesidad | Herramienta | Notas |
|---|---|---|
| Código y CI/CD | GitHub + GitHub Actions | Secrets del repositorio |
| Base de datos | Supabase (PostgreSQL) | Usar la cadena del *pooler* con `?sslmode=require` |
| Registro de modelos | Hugging Face Hub | Repo tipo *model*; token con permiso de escritura |
| Hosting | Render (Web Service, entorno Docker) | Plan gratuito se "duerme" tras inactividad |
| Local | Python 3.11, Docker (opcional), Git | |

### Variables de entorno
| Variable | Dónde | Descripción |
|---|---|---|
| `DATABASE_URL` | Render, GitHub, local | Vacía ⇒ SQLite local |
| `HF_TOKEN`, `HF_MODEL_REPO` | Render, GitHub, local | Vacíos ⇒ modelo solo local |
| `ADMIN_API_KEY` | Render, local | Protege `/drift-check`, `/reload-model`, `/simulate` (cabecera `X-API-Key`). Sin ella esos endpoints quedan bloqueados |
| `GH_REPO`, `GH_PAT` | Render | `usuario/repositorio` y un token con permiso para `repository_dispatch` (clásico: `repo`; fine‑grained: *Contents: read & write*) |
| `RENDER_DEPLOY_HOOK_URL` | GitHub secret | Deploy Hook de Render |
| `OPTUNA_TRIALS` | opcional | Pruebas de Optuna (por defecto 25) |

### Secrets de GitHub (Settings → Secrets and variables → Actions)
`HF_TOKEN`, `HF_MODEL_REPO`, `DATABASE_URL`, `RENDER_DEPLOY_HOOK_URL`.

---

## 5. Ejecución local (Windows)

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt

copy .env.example .env        # dejar DATABASE_URL y HF_TOKEN vacíos; definir ADMIN_API_KEY

python -m src.data.seed_data      # siembra el Feature Store (idempotente)
python -m src.pipelines.train     # entrena y promueve v1-local
pytest -v --cov=src               # 26 pruebas

# Dos terminales, ambas con el venv activo:
uvicorn src.api.main:app --reload --port 8000     # API  -> http://localhost:8000/docs
streamlit run frontend/app.py                      # UI   -> http://localhost:8501
```

Con Docker (las variables se inyectan en ejecución, no quedan en la imagen):
```bash
docker build -t sentinelops .
docker run --env-file .env -p 8501:8501 sentinelops
```

---

## 6. Despliegue inicial en producción (orden importante)

1. **Rotar/crear credenciales** nuevas. No reutilizar claves que hayan estado en un `.env` compartido.
2. **Supabase**: crear proyecto, copiar la cadena de conexión → `DATABASE_URL`.
3. **Hugging Face**: crear token de escritura; elegir `HF_MODEL_REPO` (`usuario/sentinelops-model`).
4. **Publicar el modelo v1 desde tu máquina** con `DATABASE_URL`, `HF_TOKEN` y `HF_MODEL_REPO` en tu `.env`:
   ```bash
   python -m src.data.seed_data
   python -m src.pipelines.train      # crea el repo en HF con v1, metadata y la referencia de drift
   ```
5. **GitHub**: subir el código (sin `.env`) y crear los 4 secrets. Verificar que **CI** pasa.
6. **Render**: *New → Web Service* desde el repositorio, entorno **Docker**. Añadir las variables de la sección 4. Copiar el *Deploy Hook* a `RENDER_DEPLOY_HOOK_URL`.
7. **Verificar**: abrir la URL pública; la píldora debe mostrar `ONLINE · v1 (HF Hub)`.

> Solo el puerto del dashboard queda público. La API escucha en `localhost:8000` dentro del contenedor. Si se quiere exponer `/predict` a clientes externos, desplegar la API como un segundo servicio.

---

## 7. Pipelines de integración y mantenimiento continuo

### CI — `ci-tests.yml` (en cada push / PR a `main`)
`ruff` → siembra aislada (SQLite) → `pytest` con cobertura mínima 60 % (actual ≈ 87 %) → *build* de la imagen Docker.

### Auditoría de drift — `drift-check.yml` (cada 6 h o manual)
Calcula drift con Evidently sobre las últimas 80 muestras **legítimas** (los ataques confirmados se excluyen) frente a la referencia. Si `drift_share ≥ 0.35` y hay drift de dataset, invoca `ct-retrain.yml`.

### CT/CD — `ct-retrain.yml` (drift, `repository_dispatch` o manual)
```mermaid
flowchart LR
    A[Drift confirmado] --> B[Optuna: 25 pruebas, CV sobre F1]
    B --> C[Challenger]
    C --> D{"F1 ≥ 0.80 y<br/>F1 ≥ champion<br/>(mismo hold-out)"}
    D -- no --> E[Rechazado: producción intacta]
    D -- sí --> F["Commit atómico a HF:<br/>bundle + metadata + model card + referencia drift"]
    F --> G[Deploy hook de Render]
    G --> H[API carga el nuevo champion]
```
* Un solo reentrenamiento a la vez (`concurrency`).
* La **referencia de drift se actualiza al promover** (últimos 200 eventos legítimos), de modo que un cambio sostenido deja de reportarse como drift y no hay bucle de reentrenamientos.
* El paso de Render **falla** si el secret no existe, para evitar despliegues omitidos en silencio.

### Disparo manual desde el dashboard
*Run drift audit* (con opción de despachar el reentrenamiento) y *Hot‑reload production model*.

---

## 8. Pruebas de funcionamiento (mantenimiento e IC)

| Archivo | Qué valida |
|---|---|
| `test_data_and_model.py` | Esquema de datos; F1 > 0.9 y FPR < 0.05; el modelo sin Black Friday genera falsos positivos y reentrenar con esos datos los elimina |
| `test_rl.py` | LinUCB aprende a bloquear ataques y permitir tráfico normal; semántica de recompensa; serialización del estado |
| `test_promotion.py` | Puerta champion/challenger (sin campeón, mejor, peor, bajo el mínimo, tolerancia) |
| `test_drift.py` | Sin drift entre muestras iguales; Black Friday detectado; el umbral controla la decisión |
| `test_api.py` | Salud, predicción normal/ataque, validación (422), autenticación (401), simulación, recarga, drift |
| `test_pipeline_and_persistence.py` | Pipeline completo genera artefactos; el 2.º entrenamiento se compara con el campeón; estado RL sobrevive reinicios |

### Prueba de aceptación del ciclo completo (demo)
1. *Normal baseline* → pocas anomalías. 2. *Black Friday* → suben las anomalías (falso positivo del v1). 3. *Run drift audit* → drift confirmado. 4. En GitHub → Actions corre **CT & CD**. 5. El log muestra la promoción de v2 con mejor F1 que el campeón. 6. Render redeploya; el dashboard muestra `v2`. 7. *Black Friday* otra vez → anomalías ≈ 0 y sin nuevo reentrenamiento.

---

## 9. Operación y solución de problemas

| Síntoma | Causa probable | Acción |
|---|---|---|
| Píldora "BACKEND WARMING UP" | Instancia gratuita dormida | Esperar ~1 min |
| `401` al usar botones | Falta `ADMIN_API_KEY` en el entorno del dashboard/API | Definirla (misma en ambos) |
| CT termina en "Challenger rejected" | F1 < 0.80 o peor que el campeón | Revisar datos etiquetados recientes; inyectar más muestras del nuevo régimen |
| CT falla en el paso Render | Secret `RENDER_DEPLOY_HOOK_URL` ausente | Crearlo |
| `Not enough labeled samples` | Feature Store vacío | `python -m src.data.seed_data` |
| El drift‑check programado no corre | GitHub desactiva *schedules* tras 60 días sin actividad en el repo | Hacer un commit o lanzarlo manualmente |

## 10. Limitaciones conocidas
* Datos sintéticos; en producción real las etiquetas llegarían de revisión de incidentes (*feedback*), no del simulador.
* Un ataque no confirmado (sin etiqueta) podría interpretarse como drift; los ataques confirmados se excluyen de la ventana de drift.
* LinUCB es un bandit contextual (RL de un paso), con recompensa diseñada a mano.
* El estado del agente RL se guarda por versión de modelo; al promover un modelo nuevo se parte del calentamiento offline.
