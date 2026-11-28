# Visual Editor Demo - "One Run, Four Pods" (Elyra walk-through)

A **safe, runnable** 4-node pipeline to demo the built-in visual pipeline editor
(Elyra) in the workbench. It mirrors the production story
(`fetch -> train -> evaluate -> report`) but is tiny (2 tickers, 1 year, 80 trees)
and writes **only** under `s3://<bucket>/editor-demo/<tag>/` in the artifact store.
The served production model (`stock-xgboost/model.bst`) is **never touched** - no
retraining, no redeploy, nothing for the Streamlit app to notice.

Nodes hand off data through the artifact store on purpose: each Elyra node runs as
its own pod with its own scratch volume, so S3 is the handoff point (a nice platform
talking point).

## Files

| File | Node | Reads | Writes |
|---|---|---|---|
| `01-fetch-data.ipynb` | 1 | Yahoo Finance | `raw.parquet` |
| `02-train-demo-model.ipynb` | 2 | `raw.parquet` | `model.bst`, `feature_columns.json` |
| `03-evaluate-model.ipynb` | 3 | model + data | `metrics.json`, `eval_predictions.parquet` |
| `04-generate-report.ipynb` | 4 | metrics + predictions | `report.png` |

Optional env vars (set per node in the editor's Properties panel, defaults in code):
`DEMO_TAG` (default `walkthrough`), `TICKERS` (default `AAPL,MSFT`), `LOOKBACK` (default `1y`).

## One-time setup in the workbench (~5 min)

1. **Runtime image** (the container Elyra nodes run in):
   File -> New -> Runtime image
   - Name: `datascience-py312`
   - Image name:
     `image-registry.openshift-image-registry.svc:5000/redhat-ods-applications/s2i-generic-data-science-notebook:3.5`
   (same image as this workbench - already cached on the cluster nodes)

2. **Data Science Pipelines runtime config** (where Elyra submits):
   File -> New -> Data Science Pipelines runtime (or create it from the Submit dialog)
   - Data Science Pipelines API endpoint:
     `https://ds-pipeline-dspa-user-micyang.apps.ocp.cloud.rhai-tmm.dev`
   - Authentication type: existing credentials
     - Username: any string (e.g. `api-token`)
     - Token: your `oc whoami -t` token (**expires ~daily** - refresh right before demoing)
   - Cloud object storage:
     - Endpoint: `http://s3.openshift-storage.svc:80`
     - Bucket: `stock-models-bb265327-52d0-41d1-8924-0ea0e06cb621`
     - Username / Password: the `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`
       values from the `stock-data` data connection
       (Dashboard -> Data connections, or `oc get secret stock-data -o yaml`)

## Walk-through WITHOUT running (easiest - zero setup)

The graph is **pre-built and pre-wired** in `visual-demo.pipeline`. No runtime config,
no token, no S3 - those are only needed at Submit time.

1. `git pull` in the workbench terminal
2. In Jupyter, open `training/visual-editor-demo/visual-demo.pipeline` - the canvas
   opens with the four nodes already wired `01 -> 02 -> 03 -> 04`
3. Walk the DAG left to right: click each node to show its Properties panel
   (runtime image, `DEMO_TAG` env var), hover the arrows, narrate the S3 handoffs.
   You never have to press Submit.

(Validated against the exact Elyra version shipped in the workbench: the file parses
cleanly with correct wiring, images and env vars.)

## Build the graph in the editor (fallback, if you want to demo assembly)

If you prefer to build it live, or the pre-built file ever fails to open:

1. File -> New -> Pipeline Editor
2. Double-click the canvas background -> browse this folder -> add the four
   notebooks in order
3. Wire arrows: `01 -> 02 -> 03 -> 04` (drag from a node's output port to the next
   node's input port)
4. For each node, open Properties and:
   - Runtime image: `datascience-py312`
   - (optional) set `DEMO_TAG` under Environment Variables - use a fresh tag for
     each demo run so artifacts do not overwrite each other
5. Save as `visual-demo.pipeline` in this folder

## Submit and walk through

1. Click **Submit pipeline** (play icon) -> name it `visual-demo-<date>` ->
   choose the runtime config -> OK
2. Dashboard -> Data Science Pipelines -> Runs -> watch the DAG light up node by
   node (each node = one pod; Elyra compiles the canvas to KFP and DSP runs it)
3. Suggested narration per node:
   - node 1: "platform pulls the data - I never manage pods or credentials"
   - node 2: "13 relative features, 80/20 time split - same parity story as production"
   - node 3: "metrics computed and recorded - the platform keeps the lineage"
   - node 4: "and a visual artifact - everything landed in the artifact store"
4. Point at the run's **Artifacts** tab: every notebook output is tracked there.

## Troubleshooting

- **401 / Forbidden on submit** -> runtime config token expired: refresh
  `oc whoami -t` and edit the runtime config.
- **First node slow to start** -> the node image is cached on the cluster, but the
  first bootstrapper pass plus `%pip install` adds ~1-2 minutes. Rehearse once so
  the demo shows warm timings.
- **KeyError: AWS_ACCESS_KEY_ID in node logs** -> the runtime config's storage
  credentials were not saved; re-enter username/password from the `stock-data`
  data connection.
- **Yfinance returned no data** -> cluster egress hiccup; just re-run.
