# AGENTS.md — guidance for AI coding sessions

Demo repo: a stock next-day predictor on **Red Hat OpenShift AI** (TMM cluster).
Streamlit app + KFP v2 training pipeline + KServe model serving + GitHub Pages demo site.
Full story in `README.md`; animated/architecture demo in `demo/`.

## Repo layout & contracts

- `common/features.py` — **single source of truth** for the 13 ticker-agnostic features.
  Used by the app AND the notebook. `training/pipeline.py` contains an *inlined copy*
  (with a parity contract comment): if features change, update all three, recompile,
  retrain. Never let them drift.
- `app/` — Streamlit UI + `predictor.py` (KServe v2 REST client). Runs standalone as a
  visualizer when `MODEL_URL` is unset (predictions disabled with a banner).
- `training/pipeline.py` — compiles to `training/stock-training-pipeline.yaml`
  (`python training/pipeline.py` or `make compile-pipeline`). The compiled YAML is the
  artifact imported in the RHOAI dashboard.
- `deploy/` — kustomize manifests (namespace hardcoded: `user-micyang`), BuildConfig,
  workbench CR.
- `demo/` + `index.html` — GitHub Pages site (pushing to `main` auto-redeploys, ~1 min).

## Key commands

```bash
source .venv/bin/activate
streamlit run app/app.py            # local app (visualizer mode without MODEL_URL)
python training/pipeline.py         # compile pipeline -> training/stock-training-pipeline.yaml
make rebuild                        # on-cluster image build + roll the Streamlit app
oc apply -k deploy                  # apply manifests to project user-micyang
```

- Verify app changes headless with Streamlit's testing framework:
  `AppTest.from_file("app/app.py").run()` — assert no exception, count charts/buttons.
  There is no other test suite; this is the verification pattern.
- Verify pipeline changes by: compiling, checking the compiled YAML is **byte-pure ASCII**,
  and validating all flow `target/from/to/glow` refs resolve to nodes.

## Cluster facts (TMM — api.ocp.cloud.rhai-tmm.dev, project user-micyang)

- Session is a **non-admin** user; everything is self-service. `oc` tokens expire ~daily —
  re-login with a fresh token when commands start timing out.
- Live endpoints: app `https://stock-demo-ui-user-micyang.apps.ocp.cloud.rhai-tmm.dev`,
  model `http://stock-xgboost-predictor.user-micyang.svc.cluster.local:8080` (**port 8080
  explicit** — the predictor Service is headless, so its 80→8080 mapping never applies).
- Model artifact: `s3://stock-models-…/stock-xgboost/model.bst` (ODF bucket via the
  `stock-data` data connection — this dashboard names secrets WITHOUT the
  `aws-connection-` prefix).
- Pipeline REST API (works with `oc` token): `https://ds-pipeline-dspa-user-micyang.apps…`
  — create runs via `POST /apis/v2beta1/runs` with body `{"display_name": …,
  "pipeline_version_reference": {…}, "runtime_config": {"parameters": {…}}}`
  (`display_name`, NOT `name`). Upload pipelines via `POST /apis/v2beta1/pipelines/upload?name=…`
  (multipart field `uploadfile`).

## Hard-won gotchas (each one broke a real deploy)

- **ASCII-only in the compiled pipeline.** DSP's MariaDB rejects multi-byte UTF-8 in the
  runtime manifest (Error 1366) — arrows/emoji in prose end up in the YAML and the run
  fails with a misleading dashboard error. Validate compiled output byte-by-byte.
- **XGBoost model format**: `>=2.1` saves UBJSON by default for `.bst`, which older MLServer
  runtimes can't read. Save as `model.deprecated` (legacy binary) and rename to `model.bst`.
  xgboost is pinned `>=2.1,<3` for training.
- **KFP components are standalone scripts**: imports must exist inside each component
  function body (`import os` was missing once → NameError mid-run). Module-level imports
  don't carry over.
- **`make rebuild`, not just a build**: the ImageStream trigger does NOT auto-roll the
  Deployment on this cluster — `oc rollout restart` is required after every build.
- **Streamlit API**: use `width="stretch"`, not `use_container_width` (removed in new
  versions). Cards/pages must not nest `<a>` tags — a nested link inside a card anchor
  breaks the card and leaks a stray grid box (browsers close the outer anchor early).
- **Workbench CR gotchas** (`deploy/workbench.yaml`): use `jupyter-*` image tags
  (`runtime-*` are S2I bases without a Jupyter entrypoint); the image-selection annotation
  must be `name:tag`; the controller's NetworkPolicy only allows ingress from
  `redhat-ods-applications` — the additive router policy in the manifest is required for
  the route; the repo is pre-cloned into the PVC (a clone in a side pod without the PVC
  mount is lost).
- **`.venv` has absolute paths** — if the repo moves, delete and rebuild it.
- Container build context honors `.dockerignore` — keep `.venv`/`.git`/`training` excluded
  or binary builds upload gigabytes.
