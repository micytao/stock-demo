# 📈 Stock Next-Day Predictor — an OpenShift AI demo

An end-to-end, modern MLOps demo on **Red Hat OpenShift AI**:

- A **Streamlit** UI visualizes daily OHLCV pulled live from **Yahoo Finance** (`yfinance`)
- **One XGBoost model** — trained on ticker-agnostic *relative* features — predicts the **next trading day's return**, converted to a predicted close **on the fly**
- The model is served on **OpenShift AI single-model serving (KServe)** with the stock **XGBoost runtime**
- The Streamlit app runs **containerized (UBI9) on the same cluster** and calls the model over the in-cluster network — no database, nothing persisted

> ⚠️ **Educational demo only — not financial advice.** Yahoo Finance data may be
> delayed, and a statistical model cannot reliably predict markets. Daily-return
> direction accuracy of a few points above a coin flip is *realistic* — the demo
> is about the platform flow, not alpha.

## Architecture

```text
┌──────────────────────────── OpenShift ─────────────────────────────┐
│                                                                     │
│  ┌────────────────────┐  KServe v2 REST   ┌──────────────────────┐  │
│  │  Streamlit app      │─────────────────▶│  XGBoost model        │  │
│  │  (Deployment+Route) │  in-cluster svc  │  (single-model serv.) │  │
│  └─────────┬──────────┘                  └──────────▲───────────┘  │
│            │ yfinance (outbound)                    │ loads        │
│            ▼                                        │              │
│     Yahoo Finance API               ┌───────────────┴────────────┐ │
│                                     │  S3 data connection         │ │
│                                     │   stock-xgboost/model.bst   │ │
│                                     │   + training-data.parquet   │ │
│                                     └───────────────▲────────────┘ │
│                                                     │ upload       │
│                                     ┌───────────────┴────────────┐ │
│                                     │  Workbench notebook         │ │
│                                     │  (training + eval)          │ │
│                                     └─────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────┘
```

### Design notes

| Decision | Why |
|---|---|
| **No database** | Charts fetch live + in-memory cache (`st.cache_data`, 1h TTL). Training data is snapshotted to parquet next to the model in S3 for reproducibility. |
| **Predict on the fly** | Button click → feature vector → KServe REST → dashed marker on the chart. Fresh, interactive, zero storage. |
| **One model, whole watchlist** | Features are *relative* (returns, MA gaps, RSI, volume ratios) and the target is the next-day *return* — stationary and comparable across tickers. |
| **Shared feature module** | `common/features.py` is imported by both the app and the training notebook, so the model is always served exactly what it was trained on. |

## 🎬 Animated demo flow

**Live: <https://micytao.github.io/stock-demo/>** — a landing page linking to
the animated walkthrough and the running app.

`demo/stock-demo-flow.html` — an animated, clickable walkthrough of the entire
journey (built with [FlowStory](https://github.com/noyitz/flowstory)): the
OpenShift AI platform, ObjectBucketClaims on ODF, the training pipeline,
KServe model serving and the Streamlit app.

```bash
open demo/stock-demo-flow.html   # needs internet (loads the FlowStory CDN)
```

Four flows: **Setup** · **Training Pipeline Run** · **Model Serving + App** ·
**Runtime: Predict on the fly**. Personas: **Cluster Admin** (enables the
platform and provisions storage), **Data Scientist** (owns the ML workflow) and
**User** (consumes the app). Click any node for the exact commands and details.

A static **architecture diagram** also lives at
[`demo/architecture.html`](https://micytao.github.io/stock-demo/demo/architecture.html)
— numbered data flows, persona ownership, self-contained (works offline).

## Repository layout

```text
stock-demo/
├── app/
│   ├── app.py                 # Streamlit UI
│   ├── predictor.py           # KServe v2 REST client
│   └── requirements.txt
├── common/                    # shared by app + training (single source of truth)
│   ├── features.py            # feature engineering (13 relative features)
│   └── tickers.py             # watchlist
├── training/
│   ├── 01-train-model.ipynb        # interactive training (workbench)
│   ├── pipeline.py                 # KFP v2 pipeline: fetch → train → evaluate → upload
│   ├── stock-training-pipeline.yaml # compiled pipeline for dashboard import
│   ├── requirements.txt
│   └── requirements-pipeline.txt
├── deploy/
│   ├── kustomization.yaml
│   ├── streamlit-deployment.yaml   # Deployment + Service + Route
│   └── model-serving-reference.yaml # (optional) declarative InferenceService
├── Containerfile              # UBI9 python-311, non-root
├── Makefile                   # run / build / push / deploy shortcuts
└── README.md
```

## App configuration (environment variables)

| Variable | Required | Meaning |
|---|---|---|
| `MODEL_URL` | for predictions | In-cluster URL of the InferenceService, e.g. `http://stock-xgboost.stock-demo.svc.cluster.local` |
| `MODEL_NAME` | no | Model name as deployed (default `stock-xgboost`) |
| `MODEL_TOKEN` | no | Bearer token, only if the serving route requires auth |

Without `MODEL_URL` the app runs in **visualizer mode**: charts work, the
prediction button is disabled with a friendly banner.

## Part 0 — Run locally (visualizer mode)

```bash
cd ~/stock-demo
python3 -m venv .venv && source .venv/bin/activate
pip install -r app/requirements.txt
streamlit run app/app.py        # or: make run
```

Open http://localhost:8501 — pick tickers, browse charts. Predictions light up
once Part 2/3 are done (or point `MODEL_URL` at any KServe endpoint).

## Part 1 — Train the model on OpenShift AI

1. `oc login` to the cluster, then in the OpenShift AI dashboard create a
   **Data Science Project** (e.g. `stock-demo`).
2. Attach a **data connection** (S3) to the project — demo clusters usually
   have object storage pre-provisioned.
3. Create a **workbench** (e.g. *Standard Data Science* image) and clone this
   repository into it (or upload `training/` + `common/`).
4. Open `training/01-train-model.ipynb` and **Run All**. It will:
   - pull 5y of daily data for AAPL, MSFT, NVDA, GOOGL, AMZN, META,
   - train one XGBoost model on pooled relative features (80/20 time split),
   - report MAE vs a "tomorrow = today" baseline + directional accuracy,
   - save `model.bst`, `feature_columns.json` and `training-data.parquet`,
   - upload everything to `s3://<bucket>/stock-xgboost/`.

## Part 1b — Train via Data Science Pipeline (KFP v2)

The same flow as the notebook, as a four-step pipeline you can import, run,
re-run and share from the dashboard:

```text
fetch-data ──▶ train-model ──▶ evaluate-model ──▶ upload-model
```

1. **Compile** (locally or in a workbench):

   ```bash
   pip install -r training/requirements-pipeline.txt
   python training/pipeline.py    # or: make compile-pipeline
   ```

   A pre-compiled `training/stock-training-pipeline.yaml` ships with the repo.

2. **Prerequisite** — an S3 data connection in the project named `stock-data`
   (its secret `aws-connection-stock-data` feeds the upload step). Either:
   - create it in the dashboard (*Data connections → Add*) and run with
     `skip_upload=false`, or
   - run **without S3** by keeping `skip_upload=true` and creating a
     placeholder secret so the upload pod starts (model is downloadable from
     the run's Artifacts tab):

     ```bash
     oc create secret generic aws-connection-stock-data \
       --from-literal=AWS_ACCESS_KEY_ID=unused \
       --from-literal=AWS_SECRET_ACCESS_KEY=unused \
       --from-literal=AWS_S3_ENDPOINT=unused \
       --from-literal=AWS_S3_BUCKET=unused
     ```

3. **Import** — dashboard → project → *Pipelines* → **Import pipeline** →
   upload `training/stock-training-pipeline.yaml`.

4. **Run** — click the pipeline → *Create run* → adjust parameters
   (tickers, lookback, `require_beats_naive`, `skip_upload`) → Launch.

5. **Watch** — the run graph shows all four pods; check the *Metrics* tab
   (MAE vs naive baseline, directional accuracy) and the *Artifacts* tab
   (model, feature columns, HTML evaluation report).

> Feature parity note: the feature engineering inside the pipeline is kept
> identical to `common/features.py` — if you change one, change the other,
> recompile, retrain. The `feature_columns.json` artifact is the cross-check
> for the serving side.

## Part 2 — Deploy the model (single-model serving)

In the dashboard: **Data Science Projects → stock-demo → Models → Deploy model**

- Model name: `stock-xgboost`
- Model location: the data connection + `stock-xgboost/` prefix
- Serving runtime: **XGBoost server**
- External route: disabled (the app talks to it in-cluster)

The in-cluster endpoint is then:

```text
http://stock-xgboost.stock-demo.svc.cluster.local/v2/models/stock-xgboost
```

Smoke-test it from inside the cluster:

```bash
oc project stock-demo
oc run curl-test --rm -it --image=curlimages/curl --restart=Never -- \
  curl -s http://stock-xgboost.stock-demo.svc.cluster.local/v2/models/stock-xgboost/ready
```

Prefer declarative? See `deploy/model-serving-reference.yaml` — but the
dashboard is the supported path and handles the data-connection wiring.

## Part 3 — Containerize & deploy the Streamlit app

```bash
# 1. Build & push the image (edit Makefile IMAGE or pass IMG=)
make build IMAGE=quay.io/<you>/stock-demo-ui
podman login quay.io
make push IMAGE=quay.io/<you>/stock-demo-ui

# 2. Point the manifests at your image + model URL
edit deploy/streamlit-deployment.yaml   # image + MODEL_URL
edit deploy/kustomization.yaml          # namespace + image

# 3. Deploy
oc new-project stock-demo   # if needed
oc apply -k deploy          # or: make deploy

# 4. Open the app
oc get route stock-demo-ui -o jsonpath='{.spec.host}'
```

To update the model URL later without editing files:

```bash
oc set env deployment/stock-demo-ui MODEL_URL=http://stock-xgboost.stock-demo.svc.cluster.local
```

## Part 4 — Suggested demo script

1. **Local/visualizer mode** — live Yahoo Finance candles, multi-ticker tabs,
   volume, period stats. "Everything you see is fetched live and cached in memory."
2. **Show the model** — the pipeline run in the dashboard (four pods:
   fetch → train → evaluate → upload) or the workbench notebook: 13 relative
   features pooled across 6 tickers, honest MAE/directional-accuracy vs a
   naive baseline, logged to the run's Metrics tab.
3. **Show the serving** — single-model serving in the dashboard; hit the
   `/ready` endpoint with curl.
4. **The money shot** — click **🔮 Predict next close**: features computed
   client-side, KServe v2 REST call, dashed marker appears on the chart.
5. **Portability story** — one shared `features.py` guarantees
   train/serve parity; swap the model type without touching the app.

## Troubleshooting

| Symptom | Fix |
|---|---|
| "No data returned for …" | Yahoo rate-limited — wait a minute; the 1h cache usually hides this. |
| Prediction banner "Model not connected" | Check `MODEL_URL`/`MODEL_NAME` env on the Deployment; verify with the curl smoke-test. |
| First prediction is slow | Knative cold-start on the model pod; subsequent calls are fast. |
| 401/403 on `/infer` | Serving route requires auth — set `MODEL_TOKEN` (see `streamlit-deployment.yaml`). |
| `000` / connection refused to the model URL | The predictor Service is headless (ClusterIP: None) — the service port mapping does not apply; use the pod port explicitly: `:8080`. |
| New build didn't roll the app | The image trigger is unreliable on this cluster — after `oc start-build`, run `oc rollout restart deployment/stock-demo-ui` (or just `make rebuild`). |
| Pipelines tab missing in the dashboard | Data Science Pipelines not enabled for the project — run the notebook (Part 1) instead, or ask the admin. |
| Upload pod stuck in `CreateContainerConfigError` | The data connection secret `aws-connection-stock-data` doesn't exist — create the data connection or the placeholder secret (Part 1b, step 2). |
| `fetch-data` step fails with no data | Yahoo Finance blocked cluster egress — retrain via the workbench notebook (Part 1) as fallback. |
| `pip install` fails in the container build | Run `podman login registry.access.redhat.com` once, or use a public mirror. |
| Can't create the serving platform | Ask the cluster admin to enable **single-model serving** (KServe) for OpenShift AI. |

## What to ask your cluster admin (non-admin checklist)

- OpenShift AI installed with the **single-model serving platform** enabled
- Quota to create a project, workbench, and one model deployment
- (Optional) an image pull secret if your quay.io repo is private
