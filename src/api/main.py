"""SentinelOps inference & self-healing API."""
import json
import os
import secrets
import threading
from typing import Literal, Optional

import joblib
import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field

from src.data.database import (
    FEATURE_COLUMNS,
    count_traffic_rows,
    fetch_recent_traffic,
    init_db,
    insert_traffic_records,
    load_rl_state,
    save_rl_state,
)
from src.data.seed_data import generate_traffic_batch, seed_database
from src.models.rl_mitigator import LinUCBMitigator
from src.pipelines.drift_monitor import check_drift_and_trigger
from src.pipelines.train import LOCAL_BUNDLE_PATH, LOCAL_META_PATH, hf_config, run_training_pipeline

load_dotenv()

app = FastAPI(title="SentinelOps AI Inference & Self-Healing API", version="2.0.0")

RL_SAVE_EVERY = 25  # persist the bandit state every N online updates


def require_admin(x_api_key: str = Header(default="")):
    """Protects operational endpoints. If ADMIN_API_KEY is not configured, they stay locked."""
    expected = os.getenv("ADMIN_API_KEY", "")
    if not expected or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


class TrafficEvent(BaseModel):
    requests_per_min: float = Field(ge=0, le=100_000)
    avg_latency_ms: float = Field(ge=0, le=60_000)
    payload_size_bytes: float = Field(ge=0, le=100_000_000)
    error_4xx_5xx_ratio: float = Field(ge=0, le=1)
    unique_endpoints_count: int = Field(ge=0, le=10_000)
    user_agent_entropy: float = Field(ge=0, le=10)
    # Optional ground-truth feedback (only available in simulations / labelled replays).
    traffic_regime: Optional[Literal["normal", "ddos", "black_friday"]] = None


class ModelManager:
    def __init__(self):
        self.bundle = None
        self.metadata: dict = {}
        self.model_version = "v0-local"
        self.active_version = "v0-local"
        self.lock = threading.Lock()
        self._updates_since_save = 0
        self.load_latest_model()

    def load_latest_model(self):
        hf = hf_config()
        bundle, meta, source = None, {}, "local"

        if hf:
            token, repo = hf
            try:
                bundle_path = hf_hub_download(repo_id=repo, filename="production_bundle.joblib", repo_type="model", token=token, force_download=True)
                meta_path = hf_hub_download(repo_id=repo, filename="metadata.json", repo_type="model", token=token, force_download=True)
                with open(meta_path, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)
                bundle, source = joblib.load(bundle_path), "HF Hub"
            except Exception as exc:
                print(f"Falling back to local bundle ({exc})")

        if bundle is None:
            if not os.path.exists(LOCAL_BUNDLE_PATH):
                if count_traffic_rows() == 0:
                    seed_database()
                run_training_pipeline()
            bundle = joblib.load(LOCAL_BUNDLE_PATH)
            if os.path.exists(LOCAL_META_PATH):
                with open(LOCAL_META_PATH, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)

        version = meta.get("version", "v0-local")
        # Restore the online-learned bandit state for this exact model version, if any.
        try:
            saved = load_rl_state(version)
            if saved:
                bundle["rl_agent"] = LinUCBMitigator.from_dict(json.loads(saved))
        except Exception as exc:
            print(f"Could not restore RL state ({exc})")

        with self.lock:
            self.bundle, self.metadata = bundle, meta
            self.model_version = version
            self.active_version = f"{version} ({source})"
            self._updates_since_save = 0

    def persist_rl(self, force: bool = False):
        self._updates_since_save += 1
        if force or self._updates_since_save >= RL_SAVE_EVERY:
            try:
                save_rl_state(self.model_version, json.dumps(self.bundle["rl_agent"].to_dict()))
                self._updates_since_save = 0
            except Exception as exc:
                print(f"RL state persistence failed: {exc}")


init_db()
model_manager = ModelManager()


def _process(features: dict, regime: Optional[str]) -> tuple[dict, dict]:
    """Scores one event, selects a mitigation action and updates the bandit. Caller must hold the lock."""
    detector = model_manager.bundle["detector"]
    rl_agent = model_manager.bundle["rl_agent"]

    x = np.array([[features[c] for c in FEATURE_COLUMNS]], dtype=float)
    pred = detector.predict(x)
    is_anom = int(pred["is_anomaly"][0])
    score = float(pred["anomaly_score"][0])

    context = np.append(detector.scaler.transform(x)[0], score)
    action_idx, action_label = rl_agent.select_action(context)
    # Without ground-truth feedback the detector's own verdict is used as a proxy.
    reward_regime = regime or ("ddos" if is_anom else "normal")
    reward = rl_agent.compute_reward(action_idx, is_anom, reward_regime)
    rl_agent.update(action_idx, context, reward)
    model_manager.persist_rl()

    record = dict(features)
    record.update({
        "traffic_regime": regime or "unknown",
        "anomaly_score": round(score, 4),
        "is_anomaly": is_anom,
        "rl_action": action_label,
        "reward": reward,
    })
    response = {
        "model_version": model_manager.active_version,
        "is_anomaly": is_anom,
        "anomaly_score": round(score, 4),
        "pc1": round(float(pred["pc1"][0]), 4),
        "pc2": round(float(pred["pc2"][0]), 4),
        "rl_action": action_label,
        "reward": reward,
        "cumulative_reward": round(rl_agent.cumulative_reward, 2),
    }
    return response, record


@app.get("/health")
def health():
    return {"status": "healthy", "active_model_version": model_manager.active_version}


@app.get("/model-info")
def model_info():
    return {"active_model_version": model_manager.active_version, "metadata": model_manager.metadata}


@app.post("/predict")
def predict_traffic(event: TrafficEvent):
    features = {c: getattr(event, c) for c in FEATURE_COLUMNS}
    with model_manager.lock:
        response, record = _process(features, event.traffic_regime)
    insert_traffic_records([record])
    return response


@app.post("/simulate", dependencies=[Depends(require_admin)])
def simulate(regime: Literal["normal", "ddos", "black_friday"] = "normal", n: int = Query(30, ge=1, le=500)):
    """Generates a synthetic batch server-side and runs it through the full inference pipeline."""
    batch = generate_traffic_batch(n, regime=regime, seed=None)
    records, actions, anomalies = [], {}, 0
    with model_manager.lock:
        for row in batch.to_dict(orient="records"):
            features = {c: (int(row[c]) if c == "unique_endpoints_count" else float(row[c])) for c in FEATURE_COLUMNS}
            response, record = _process(features, regime)
            records.append(record)
            anomalies += response["is_anomaly"]
            actions[response["rl_action"]] = actions.get(response["rl_action"], 0) + 1
        cumulative = round(model_manager.bundle["rl_agent"].cumulative_reward, 2)
    insert_traffic_records(records)
    return {"regime": regime, "processed": len(records), "anomalies": anomalies, "actions": actions,
            "cumulative_reward": cumulative}


@app.post("/drift-check", dependencies=[Depends(require_admin)])
def run_drift_check(trigger: bool = True):
    return check_drift_and_trigger(trigger=trigger)


@app.post("/reload-model", dependencies=[Depends(require_admin)])
def reload_model():
    with model_manager.lock:
        model_manager.persist_rl(force=True)
    model_manager.load_latest_model()
    return {"status": "reloaded", "active_model_version": model_manager.active_version}


@app.get("/recent-logs")
def get_recent_logs(limit: int = Query(100, ge=1, le=2000)):
    df = fetch_recent_traffic(limit=limit).fillna(0)
    df["created_at"] = df["created_at"].astype(str)
    return df.to_dict(orient="records")
