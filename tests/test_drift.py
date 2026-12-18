from src.data.database import FEATURE_COLUMNS
from src.data.seed_data import generate_traffic_batch
from src.pipelines.drift_monitor import compute_drift


def _frame(regime, n, seed):
    return generate_traffic_batch(n, regime, seed=seed)[FEATURE_COLUMNS]


def test_no_drift_between_samples_of_the_same_regime():
    result = compute_drift(_frame("normal", 500, 1), _frame("normal", 80, 2))
    assert result["drift_detected"] is False
    assert result["should_retrain"] is False


def test_legitimate_surge_is_detected_as_drift():
    result = compute_drift(_frame("normal", 500, 1), _frame("black_friday", 80, 2))
    assert result["drift_detected"] is True
    assert result["should_retrain"] is True
    assert set(result["columns"]) == set(FEATURE_COLUMNS)
    assert result["columns"]["requests_per_min"]["drift"] is True


def test_threshold_controls_retraining_decision():
    result = compute_drift(_frame("normal", 500, 1), _frame("black_friday", 80, 2), threshold=1.1)
    assert result["drift_detected"] is True
    assert result["should_retrain"] is False
