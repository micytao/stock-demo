"""Client for the time-series model served on Red Hat OpenShift AI.

The model is deployed through OpenShift AI *single-model serving* (KServe).
The app talks to it over the in-cluster network using the KServe **v2
inference REST protocol**:

    GET  {MODEL_URL}/v2/models/{MODEL_NAME}/ready   -> readiness probe
    POST {MODEL_URL}/v2/models/{MODEL_NAME}/infer   -> one feature vector in,
                                                       predicted return out

Configuration (environment variables, set on the app Deployment):

    MODEL_URL    base URL of the InferenceService, e.g.
                 http://stock-xgboost.stock-demo.svc.cluster.local
    MODEL_NAME   model name as deployed (default: stock-xgboost)
    MODEL_TOKEN  optional bearer token, only needed when the serving route
                 requires authentication
"""

import os

import numpy as np
import requests
import streamlit as st

TIMEOUT_SECONDS = 10


def model_url() -> str:
    return os.getenv("MODEL_URL", "").rstrip("/")


def model_name() -> str:
    return os.getenv("MODEL_NAME", "stock-xgboost")


def model_endpoint() -> str:
    return f"{model_url()}/v2/models/{model_name()}"


@st.cache_data(ttl=60, show_spinner=False)
def model_available() -> bool:
    """Cheap readiness check, cached for a minute so Streamlit reruns don't
    hammer the endpoint."""
    if not model_url():
        return False
    try:
        resp = requests.get(f"{model_endpoint()}/ready", timeout=3)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def predict_next_return(features: np.ndarray) -> float:
    """Send one feature vector to the model, return the predicted next-day
    return (e.g. 0.0042 == +0.42%)."""
    if not model_url():
        raise RuntimeError(
            "MODEL_URL is not set — deploy the model on OpenShift AI and "
            "configure the app (see README, Part 2/3)."
        )

    payload = {
        "inputs": [
            {
                "name": "input-0",
                "shape": [1, int(features.shape[0])],
                "datatype": "FP32",
                "data": [float(v) for v in features],
            }
        ]
    }
    headers = {"Content-Type": "application/json"}
    if token := os.getenv("MODEL_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"

    resp = requests.post(
        f"{model_endpoint()}/infer", json=payload, headers=headers, timeout=TIMEOUT_SECONDS
    )
    resp.raise_for_status()
    return float(resp.json()["outputs"][0]["data"][0])
