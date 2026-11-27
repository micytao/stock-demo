"""Stock training pipeline for OpenShift AI Data Science Pipelines (KFP v2).

Compiles to ``training/stock-training-pipeline.yaml``, which you import in
the OpenShift AI dashboard (Pipelines -> Import) and run in your project.

Pipeline graph:

    fetch-data --> train-model --> evaluate-model --> upload-model

* ``train-model`` trains ONE XGBoost model on pooled, ticker-agnostic
  relative features. The feature engineering is deliberately **identical to
  ``common/features.py``** - the module the Streamlit app uses for inference -
  so training and serving stay in lock-step. If you change one, change the
  other, then recompile and retrain.
* ``evaluate-model`` logs MAE / naive-baseline MAE / directional accuracy to
  the run's Metrics tab and can optionally fail the run if the model loses
  to a "tomorrow = today" baseline.
* ``upload-model`` ships ``model.bst`` + ``feature_columns.json`` to the
  project's S3 data connection for single-model serving. Run with
  ``skip_upload=true`` to train without S3 - download the model artifact
  from the run page instead.

Compile:  python training/pipeline.py    (or: make compile-pipeline)
"""

import json
from pathlib import Path

from kfp import compiler, dsl, kubernetes

# ---------------------------------------------------------------------------
# EDIT THESE to match your project
# ---------------------------------------------------------------------------
# Name of the project's S3 data connection secret. NOTE: TMM's dashboard names
# data connection secrets WITHOUT the "aws-connection-" prefix - a connection
# named "stock-data" yields the secret "stock-data" (verified on this cluster).
S3_SECRET_NAME = "stock-data"
DEFAULT_S3_PREFIX = "stock-xgboost"


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["yfinance>=0.2.40", "pandas>=2.2", "numpy>=1.26", "pyarrow>=15"],
)
def fetch_data(tickers: str, lookback: str, dataset: dsl.Output[dsl.Dataset]):
    """Pull daily OHLCV for each ticker from Yahoo Finance into one parquet file."""
    import pandas as pd
    import yfinance as yf

    frames = []
    for ticker in [t.strip() for t in tickers.split(",") if t.strip()]:
        df = yf.download(ticker, period=lookback, interval="1d", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        df["ticker"] = ticker
        frames.append(df.reset_index())
        print(f"{ticker:>6}: {len(df)} trading days")
    if not frames:
        raise RuntimeError(
            "No data fetched - Yahoo Finance may be blocking egress from the cluster. "
            "Fallback: run training/01-train-model.ipynb in a workbench instead."
        )
    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_parquet(dataset.path)
    print(f"wrote {len(all_df)} rows for {all_df['ticker'].nunique()} tickers -> {dataset.path}")


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=[
        "xgboost>=2.1,<3",
        "scikit-learn>=1.4",
        "pandas>=2.2",
        "numpy>=1.26",
        "pyarrow>=15",
    ],
)
def train_model(
    dataset: dsl.Input[dsl.Dataset],
    trained_model: dsl.Output[dsl.Model],
    feature_columns: dsl.Output[dsl.Artifact],
    eval_data: dsl.Output[dsl.Dataset],
):
    """Train one XGBoost regressor on pooled relative features (80/20 time split).

    NOTE: The feature engineering below is deliberately identical to
    ``common/features.py`` - the module the Streamlit app imports to build
    inference vectors. Keep the two in sync: change one, change the other,
    then recompile this pipeline and retrain. ``feature_columns.json``
    (written as an artifact) is the cross-check for the serving side.
    """
    import json
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from xgboost import XGBRegressor

    # --- shared feature engineering (MUST MATCH common/features.py) --------
    RETURN_PERIODS = [1, 2, 3, 5, 10]   # multi-day returns (memory in the series)
    MA_WINDOWS = [5, 10, 20]            # moving-average windows
    VOL_WINDOWS = [5, 10]               # volatility windows (std of daily returns)
    RSI_PERIOD = 14

    FEATURE_COLUMNS = (
        [f"return_{p}d" for p in RETURN_PERIODS]
        + [f"close_ma{w}_gap" for w in MA_WINDOWS]
        + ["ma5_ma20_gap"]
        + [f"volatility_{w}d" for w in VOL_WINDOWS]
        + [f"rsi_{RSI_PERIOD}"]
        + ["volume_ratio_5d"]
    )

    def relative_strength_index(close, period=RSI_PERIOD):
        """Simple (Cutler-style) RSI based on rolling means of gains/losses."""
        delta = close.diff()
        gain = delta.clip(lower=0.0).rolling(period).mean()
        loss = (-delta.clip(upper=0.0)).rolling(period).mean()
        return 100.0 - (100.0 / (1.0 + gain / loss))

    def build_features(df):
        """Row t describes what is knowable at the close of day t; the target
        is the return from day t to day t+1."""
        out = df.copy()
        close = out["Close"]
        for p in RETURN_PERIODS:
            out[f"return_{p}d"] = close.pct_change(p)
        for w in MA_WINDOWS:
            out[f"close_ma{w}_gap"] = close / close.rolling(w).mean() - 1.0
        out["ma5_ma20_gap"] = close.rolling(5).mean() / close.rolling(20).mean() - 1.0
        daily_return = close.pct_change()
        for w in VOL_WINDOWS:
            out[f"volatility_{w}d"] = daily_return.rolling(w).std()
        out[f"rsi_{RSI_PERIOD}"] = relative_strength_index(close)
        out["volume_ratio_5d"] = out["Volume"] / out["Volume"].rolling(5).mean()
        out["target_next_return"] = close.pct_change().shift(-1)
        return out.replace([np.inf, -np.inf], np.nan)
    # --- end shared feature engineering -------------------------------------

    raw = pd.read_parquet(dataset.path)
    feats = []
    for _, group in raw.groupby("ticker"):
        g = group.set_index("Date").sort_index()
        feats.append(build_features(g).dropna(subset=FEATURE_COLUMNS + ["target_next_return"]))
    all_rows = pd.concat(feats).sort_index(kind="stable")

    # Plain numpy arrays: the served model receives raw float vectors, and
    # training/serving must agree on the exact feature order.
    X = all_rows[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = all_rows["target_next_return"].to_numpy(dtype=np.float32)

    split = int(len(X) * 0.8)  # time-ordered - never shuffle a time series
    model = XGBRegressor(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        eval_metric="mae",
    )
    model.fit(X[:split], y[:split], eval_set=[(X[split:], y[split:])], verbose=False)

    # Legacy binary format: readable by every serving runtime's xgboost loader.
    legacy = Path(trained_model.path + ".legacy")
    model.get_booster().save_model(legacy)
    legacy.replace(Path(trained_model.path))
    Path(feature_columns.path).write_text(json.dumps(FEATURE_COLUMNS))

    eval_df = pd.DataFrame(
        {
            "date": all_rows.index[split:],
            "actual": y[split:],
            "predicted": model.predict(X[split:]),
        }
    )
    eval_df.to_parquet(eval_data.path)
    print(f"trained on {split:,} rows, holding out {len(X) - split:,} rows ({len(FEATURE_COLUMNS)} features)")


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["xgboost>=2.1,<3", "pandas>=2.2", "numpy>=1.26", "pyarrow>=15"],
)
def evaluate_model(
    trained_model: dsl.Input[dsl.Model],
    eval_data: dsl.Input[dsl.Dataset],
    metrics: dsl.Output[dsl.Metrics],
    report: dsl.Output[dsl.HTML],
    require_beats_naive: bool,
):
    """Score the model vs a 'tomorrow = today' baseline; log metrics to the run."""
    import numpy as np
    import pandas as pd
    import xgboost

    booster = xgboost.Booster()
    booster.load_model(trained_model.path)

    df = pd.read_parquet(eval_data.path)
    actual = df["actual"].to_numpy()
    predicted = df["predicted"].to_numpy()

    mae = float(np.abs(predicted - actual).mean())
    naive_mae = float(np.abs(actual).mean())
    direction = float((np.sign(predicted) == np.sign(actual)).mean())

    metrics.log_metric("mae", mae)
    metrics.log_metric("naive_mae_tomorrow_eq_today", naive_mae)
    metrics.log_metric("directional_accuracy", direction)

    with open(report.path, "w") as f:
        f.write(
            "<h2>Next-day return model - holdout evaluation</h2>"
            "<table border='1' cellpadding='6'>"
            "<tr><th>metric</th><th>model</th><th>baseline (tomorrow = today)</th></tr>"
            f"<tr><td>MAE</td><td>{mae:.5f}</td><td>{naive_mae:.5f}</td></tr>"
            "</table>"
            f"<p>Directional accuracy: <b>{direction:.1%}</b> (a coin flip is 50%).</p>"
            "<p>Daily returns are close to noise - small edges are realistic. "
            "This demo is about the platform flow, not alpha.</p>"
        )
    print(f"MAE {mae:.5f} vs naive {naive_mae:.5f}; directional accuracy {direction:.1%}")

    if require_beats_naive and mae >= naive_mae:
        raise RuntimeError(
            f"Model MAE {mae:.5f} did not beat the naive baseline {naive_mae:.5f}."
        )


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["boto3>=1.34"],
)
def upload_model(
    trained_model: dsl.Input[dsl.Model],
    feature_columns: dsl.Input[dsl.Artifact],
    s3_prefix: str,
    skip_upload: bool,
):
    """Upload the model artifacts to the project's S3 data connection."""
    from pathlib import Path

    if skip_upload:
        print("skip_upload=true - download model.bst from this run's Artifacts tab instead.")
        return

    import os

    import boto3

    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["AWS_S3_ENDPOINT"],
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
    )
    bucket = os.environ["AWS_S3_BUCKET"]
    for local, name in (
        (Path(trained_model.path), "model.bst"),
        (Path(feature_columns.path), "feature_columns.json"),
    ):
        s3.upload_file(str(local), bucket, f"{s3_prefix}/{name}")
        print(f"uploaded s3://{bucket}/{s3_prefix}/{name}")


@dsl.pipeline(
    name="stock-next-day-training",
    description="Fetch daily prices -> train XGBoost next-day model -> evaluate -> upload for serving.",
)
def stock_training_pipeline(
    tickers: str = "AAPL,MSFT,NVDA,GOOGL,AMZN,META",
    lookback: str = "5y",
    s3_prefix: str = DEFAULT_S3_PREFIX,
    require_beats_naive: bool = False,
    skip_upload: bool = True,
):
    fetch = fetch_data(tickers=tickers, lookback=lookback)
    train = train_model(dataset=fetch.outputs["dataset"])
    evaluate = evaluate_model(
        trained_model=train.outputs["trained_model"],
        eval_data=train.outputs["eval_data"],
        require_beats_naive=require_beats_naive,
    )
    upload = upload_model(
        trained_model=train.outputs["trained_model"],
        feature_columns=train.outputs["feature_columns"],
        s3_prefix=s3_prefix,
        skip_upload=skip_upload,
    )
    # S3 credentials come from the project's data connection secret.
    kubernetes.use_secret_as_env(
        upload,
        secret_name=S3_SECRET_NAME,
        secret_key_to_env={
            "AWS_ACCESS_KEY_ID": "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY": "AWS_SECRET_ACCESS_KEY",
            "AWS_S3_ENDPOINT": "AWS_S3_ENDPOINT",
            "AWS_S3_BUCKET": "AWS_S3_BUCKET",
        },
    )


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "stock-training-pipeline.yaml"
    compiler.Compiler().compile(stock_training_pipeline, str(out))
    print(f"compiled -> {out}")
