"""Data-drift monitor (Evidently AI) and Continuous-Training trigger."""
import json
import os

import pandas as pd
import requests
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from huggingface_hub import hf_hub_download

from src.data.database import FEATURE_COLUMNS, fetch_recent_traffic

LOCAL_REF_PATH = "data/reference_traffic.parquet"


def load_reference() -> pd.DataFrame | None:
    """Reference window: prefer the one promoted with the production model (Hugging Face), else local."""
    token = os.getenv("HF_TOKEN", "").strip()
    repo = os.getenv("HF_MODEL_REPO", "").strip()
    if token and repo and "pega_aqui" not in token:
        try:
            path = hf_hub_download(repo_id=repo, filename="reference_traffic.parquet", repo_type="model", token=token, force_download=True)
            return pd.read_parquet(path)[FEATURE_COLUMNS]
        except Exception as exc:
            print(f"Reference not available on the Hub ({exc}); using the local one.")
    if os.path.exists(LOCAL_REF_PATH):
        return pd.read_parquet(LOCAL_REF_PATH)[FEATURE_COLUMNS]
    return None


def compute_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame, threshold: float = 0.35) -> dict:
    """Pure function (easy to unit-test): runs Evidently and summarises the result."""
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df, current_data=cur_df)
    # DataDriftPreset = DatasetDriftMetric (summary) + DataDriftTable (per-column detail).
    res = next(m["result"] for m in report.as_dict()["metrics"] if "drift_by_columns" in m["result"])
    share = float(res["share_of_drifted_columns"])
    dataset_drift = bool(res["dataset_drift"])
    return {
        "drift_detected": dataset_drift,
        "drift_share": round(share, 3),
        "drifted_columns": int(res["number_of_drifted_columns"]),
        "should_retrain": dataset_drift and share >= threshold,
        "columns": {
            col: {
                "drift": bool(info["drift_detected"]),
                "score": float(info["drift_score"]),
                "threshold": float(info.get("stattest_threshold", 0.05)),
                "test": str(info.get("stattest_name", "")),
            }
            for col, info in res["drift_by_columns"].items()
            if col in FEATURE_COLUMNS
        },
    }


def check_drift_and_trigger(window_size: int = 80, drift_threshold: float = 0.35, trigger: bool = True) -> dict:
    ref_df = load_reference()
    if ref_df is None:
        return {"drift_detected": False, "drift_share": 0.0, "should_retrain": False, "reason": "No reference dataset",
                "github_workflow_triggered": False}

    # Confirmed attacks (ground-truth feedback) are handled by the detector; they are not a shift in
    # legitimate traffic, so they are excluded from the drift window.
    recent = fetch_recent_traffic(limit=window_size * 4)
    recent = recent[recent["traffic_regime"] != "ddos"].head(window_size)
    curr_df = recent[FEATURE_COLUMNS]
    if len(curr_df) < 30:
        return {"drift_detected": False, "drift_share": 0.0, "should_retrain": False, "reason": "Insufficient live samples",
                "github_workflow_triggered": False}

    result = compute_drift(ref_df, curr_df, drift_threshold)
    result["github_workflow_triggered"] = trigger_github_retrain(result["drift_share"]) if (trigger and result["should_retrain"]) else False
    return result


def trigger_github_retrain(drift_share: float) -> bool:
    repo = os.getenv("GH_REPO")
    token = os.getenv("GH_PAT")
    if not repo or not token:
        return False
    try:
        resp = requests.post(
            f"https://api.github.com/repos/{repo}/dispatches",
            json={"event_type": "data-drift-detected", "client_payload": {"drift_share": drift_share}},
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
            timeout=10,
        )
        return resp.status_code == 204
    except requests.RequestException:
        return False


if __name__ == "__main__":
    # Used by the scheduled GitHub Actions workflow: detect only, expose the decision as a job output.
    outcome = check_drift_and_trigger(trigger=False)
    print(json.dumps(outcome, indent=2))
    output_file = os.getenv("GITHUB_OUTPUT")
    if output_file:
        with open(output_file, "a", encoding="utf-8") as fh:
            fh.write(f"retrain={'true' if outcome.get('should_retrain') else 'false'}\n")
