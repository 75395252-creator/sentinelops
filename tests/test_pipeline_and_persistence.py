import json
import os

import numpy as np

from src.data.database import load_rl_state, save_rl_state
from src.models.rl_mitigator import LinUCBMitigator
from src.pipelines import train as train_module


def test_training_pipeline_promotes_first_model_and_writes_artifacts():
    result = train_module.run_training_pipeline(n_trials=3)
    assert result["promoted"] is True
    for path in (train_module.LOCAL_BUNDLE_PATH, train_module.LOCAL_META_PATH,
                 train_module.LOCAL_CARD_PATH, train_module.LOCAL_REF_PATH):
        assert os.path.exists(path)
    meta = json.load(open(train_module.LOCAL_META_PATH, encoding="utf-8"))
    assert {"precision", "recall", "f1", "false_positive_rate", "silhouette_score"} <= set(meta["metrics"])
    assert meta["hyperparameters"].keys() >= {"n_estimators", "contamination", "max_samples"}


def test_second_run_is_compared_against_the_champion():
    before = json.load(open(train_module.LOCAL_META_PATH, encoding="utf-8"))["version_num"]
    result = train_module.run_training_pipeline(n_trials=3)
    assert result["champion_f1"] is not None  # champion was found and evaluated on the same hold-out set
    after = json.load(open(train_module.LOCAL_META_PATH, encoding="utf-8"))["version_num"]
    assert after == before + (1 if result["promoted"] else 0)


def test_rl_state_survives_a_restart_through_the_database():
    agent = LinUCBMitigator(n_features=7, alpha=0.4)
    ctx = np.ones(7)
    for _ in range(10):
        agent.update(3, ctx, 1.5)
    save_rl_state("vtest", json.dumps(agent.to_dict()))
    restored = LinUCBMitigator.from_dict(json.loads(load_rl_state("vtest")))
    assert restored.cumulative_reward == agent.cumulative_reward
    assert load_rl_state("does-not-exist") is None
