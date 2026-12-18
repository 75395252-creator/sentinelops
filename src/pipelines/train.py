"""Continuous Training pipeline: Optuna tuning -> challenger -> champion/challenger gate -> promotion."""
import json
import os
import shutil
from datetime import datetime, timezone

import joblib
import numpy as np
import optuna
import pandas as pd
from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data.database import FEATURE_COLUMNS, LABELED_REGIMES, fetch_training_data
from src.models.anomaly_detector import UnsupervisedAnomalyDetector
from src.models.rl_mitigator import LinUCBMitigator

load_dotenv()

LOCAL_BUNDLE_PATH = "data/production_bundle.joblib"
LOCAL_META_PATH = "data/metadata.json"
LOCAL_CARD_PATH = "data/MODEL_CARD.md"
LOCAL_REF_PATH = "data/reference_traffic.parquet"
CHALLENGER_PATH = "data/challenger_bundle.joblib"

MIN_F1 = 0.80  # a model below this F1 is never promoted
REF_WINDOW = 200  # drift reference = the most recent N legitimate events seen at training time


def hf_config() -> tuple[str, str] | None:
    token = os.getenv("HF_TOKEN", "").strip()
    repo = os.getenv("HF_MODEL_REPO", "").strip()
    if token and repo and "pega_aqui" not in token:
        return token, repo
    return None


def should_promote(challenger_f1: float, champion_f1: float | None, min_f1: float = MIN_F1, tolerance: float = 0.0) -> bool:
    """Promotion gate: challenger must clear an absolute floor AND not be worse than the champion
    (both evaluated on the SAME held-out test set)."""
    if challenger_f1 < min_f1:
        return False
    return champion_f1 is None or challenger_f1 >= champion_f1 - tolerance


def build_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns features, binary labels (1 = attack) and regime names, using only labeled rows."""
    df = fetch_training_data(limit=2500).dropna(subset=FEATURE_COLUMNS)
    df = df[df["traffic_regime"].isin(LABELED_REGIMES)]
    X = df[FEATURE_COLUMNS].values
    regimes = df["traffic_regime"].values
    y = (regimes == "ddos").astype(int)
    if len(X) < 100 or y.sum() < 10 or (y == 0).sum() < 10:
        raise ValueError("Not enough labeled samples in the Feature Store. Run `python -m src.data.seed_data` first.")
    return X, y, regimes


def tune_hyperparameters(X_tr: np.ndarray, y_tr: np.ndarray, n_trials: int) -> dict:
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 80, 300),
            contamination=trial.suggest_float("contamination", 0.02, 0.20),
            max_samples=trial.suggest_float("max_samples", 0.3, 1.0),
        )
        scores = []
        for tr, va in StratifiedKFold(3, shuffle=True, random_state=42).split(X_tr, y_tr):
            model = UnsupervisedAnomalyDetector(**params).fit(X_tr[tr])
            scores.append(model.evaluate_labeled(X_tr[va], y_tr[va])["f1"])
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def train_rl_agent(detector: UnsupervisedAnomalyDetector, X: np.ndarray, regimes: np.ndarray, alpha: float = 0.4) -> LinUCBMitigator:
    """Warm-start the bandit offline with the ground-truth regime as reward feedback."""
    preds = detector.predict(X)
    contexts = np.hstack([detector.scaler.transform(X), preds["anomaly_score"].reshape(-1, 1)])
    agent = LinUCBMitigator(n_features=contexts.shape[1], alpha=alpha)
    for i in np.random.default_rng(42).permutation(len(X)):
        action_idx, _ = agent.select_action(contexts[i])
        reward = agent.compute_reward(action_idx, int(preds["is_anomaly"][i]), str(regimes[i]))
        agent.update(action_idx, contexts[i], reward)
    return agent


def load_champion(hf: tuple[str, str] | None) -> tuple[dict | None, dict]:
    """Loads the current production bundle and its metadata (Hugging Face Hub, or local files)."""
    try:
        if hf:
            token, repo = hf
            meta_file = hf_hub_download(repo_id=repo, filename="metadata.json", repo_type="model", token=token, force_download=True)
            bundle_file = hf_hub_download(repo_id=repo, filename="production_bundle.joblib", repo_type="model", token=token, force_download=True)
        elif os.path.exists(LOCAL_BUNDLE_PATH) and os.path.exists(LOCAL_META_PATH):
            meta_file, bundle_file = LOCAL_META_PATH, LOCAL_BUNDLE_PATH
        else:
            return None, {}
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)
        return joblib.load(bundle_file), meta
    except Exception as exc:  # first run, repo empty, network error...
        print(f"No champion available ({exc}). The challenger will be promoted if it clears the F1 floor.")
        return None, {}


def build_model_card(version_tag: str, metadata: dict) -> str:
    m = metadata["metrics"]
    lines = [
        "---",
        "tags:",
        "- anomaly-detection",
        "- isolation-forest",
        "- reinforcement-learning",
        "- contextual-bandit",
        "- mlops",
        "library_name: scikit-learn",
        "---",
        "",
        f"# SentinelOps AI — Production Model (`{version_tag}`)",
        "",
        "Unsupervised anomaly detector (**Isolation Forest + PCA**) paired with a **LinUCB contextual bandit** "
        "for autonomous API self-healing.",
        "",
        "## Held-out test metrics (ground-truth labels used only for validation)",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Version | `{version_tag}` |",
        f"| Trained at | `{metadata['trained_at']}` |",
        f"| Training / test samples | `{metadata['training_samples']}` / `{metadata['test_samples']}` |",
        f"| Precision | `{m['precision']}` |",
        f"| Recall | `{m['recall']}` |",
        f"| F1 | `{m['f1']}` |",
        f"| False-positive rate (legit traffic flagged) | `{m['false_positive_rate']}` |",
        f"| Silhouette (unsupervised, complementary) | `{m['silhouette_score']}` |",
        f"| Davies-Bouldin (unsupervised, complementary) | `{m['davies_bouldin']}` |",
        f"| RL warm-start cumulative reward | `{metadata['rl_cumulative_reward']}` |",
        f"| Champion F1 on the same test set | `{metadata['champion_f1']}` |",
        "",
        "## Optuna-optimised hyperparameters (3-fold CV on F1)",
        "~~~json",
        json.dumps(metadata["hyperparameters"], indent=2),
        "~~~",
        "",
        "Note: data is synthetic. Labels (`ddos` = attack; `normal` / `black_friday` = legitimate) are used only to "
        "select and validate the model, never to fit the Isolation Forest.",
    ]
    return "\n".join(lines)


def run_training_pipeline(n_trials: int | None = None) -> dict:
    n_trials = n_trials or int(os.getenv("OPTUNA_TRIALS", "25"))
    hf = hf_config()
    os.makedirs("data", exist_ok=True)

    # 1. Data + stratified hold-out split
    X, y, regimes = build_dataset()
    idx = np.arange(len(X))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_te, y_tr, y_te = X[tr_idx], X[te_idx], y[tr_idx], y[te_idx]

    # 2. Hyper-parameter search (CV on the training split) and challenger fit
    best_params = tune_hyperparameters(X_tr, y_tr, n_trials)
    challenger = UnsupervisedAnomalyDetector(**best_params).fit(X_tr)
    test_metrics = challenger.evaluate_labeled(X_te, y_te)
    test_metrics.update(challenger.evaluate(X_te))

    # 3. RL warm start
    rl_agent = train_rl_agent(challenger, X_tr, regimes[tr_idx])

    # 4. Persist challenger (does NOT touch production files yet)
    bundle = {"detector": challenger, "rl_agent": rl_agent, "params": best_params}
    joblib.dump(bundle, CHALLENGER_PATH)

    # 5. Champion vs. challenger on the SAME held-out test set
    champion_bundle, champion_meta = load_champion(hf)
    champion_f1 = None
    if champion_bundle is not None:
        champion_f1 = round(champion_bundle["detector"].evaluate_labeled(X_te, y_te)["f1"], 4)

    challenger_f1 = round(test_metrics["f1"], 4)
    promote = should_promote(challenger_f1, champion_f1)
    print(f"Challenger F1={challenger_f1} | Champion F1={champion_f1} | FPR={test_metrics['false_positive_rate']:.4f} "
          f"| promote={promote}")

    result = {"promoted": promote, "challenger_f1": challenger_f1, "champion_f1": champion_f1, "metrics": test_metrics}
    if not promote:
        print("Challenger rejected. Production model unchanged.")
        return result

    # 6. Promotion
    version_num = int(champion_meta.get("version_num", 0)) + 1
    version_tag = f"v{version_num}" if hf else f"v{version_num}-local"
    metadata = {
        "version": version_tag,
        "version_num": version_num,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "training_samples": int(len(X_tr)),
        "test_samples": int(len(X_te)),
        "metrics": {k: round(float(v), 4) for k, v in test_metrics.items()},
        "rl_cumulative_reward": round(rl_agent.cumulative_reward, 2),
        "champion_f1": champion_f1,
        "hyperparameters": best_params,
    }
    model_card = build_model_card(version_tag, metadata)
    # New drift reference = most recent legitimate traffic (X is ordered newest-first), so a sustained
    # regime change stops being reported as drift once the model has been retrained on it.
    pd.DataFrame(X[y == 0][:REF_WINDOW], columns=FEATURE_COLUMNS).to_parquet(LOCAL_REF_PATH, index=False)

    shutil.copyfile(CHALLENGER_PATH, LOCAL_BUNDLE_PATH)
    with open(LOCAL_META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    with open(LOCAL_CARD_PATH, "w", encoding="utf-8") as f:
        f.write(model_card)

    if hf:
        token, repo = hf
        api = HfApi(token=token)
        api.create_repo(repo_id=repo, repo_type="model", exist_ok=True)
        # One atomic commit: bundle + metadata + model card + new drift reference
        api.create_commit(
            repo_id=repo,
            repo_type="model",
            commit_message=f"Promote {version_tag} (F1: {challenger_f1}, FPR: {test_metrics['false_positive_rate']:.4f})",
            operations=[
                CommitOperationAdd(path_in_repo="production_bundle.joblib", path_or_fileobj=LOCAL_BUNDLE_PATH),
                CommitOperationAdd(path_in_repo="metadata.json", path_or_fileobj=LOCAL_META_PATH),
                CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=LOCAL_CARD_PATH),
                CommitOperationAdd(path_in_repo="reference_traffic.parquet", path_or_fileobj=LOCAL_REF_PATH),
            ],
        )
        api.create_tag(repo_id=repo, tag=version_tag, repo_type="model", exist_ok=True)
        print(f"Challenger promoted to Hugging Face Hub as {version_tag}.")
    else:
        print(f"Challenger promoted locally as {version_tag}.")
    result["version"] = version_tag
    return result


if __name__ == "__main__":
    run_training_pipeline()
