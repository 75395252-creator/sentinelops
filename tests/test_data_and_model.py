import numpy as np

from src.data.database import FEATURE_COLUMNS
from src.data.seed_data import generate_traffic_batch
from src.models.anomaly_detector import UnsupervisedAnomalyDetector


def _dataset():
    normal = generate_traffic_batch(400, "normal", seed=1)[FEATURE_COLUMNS].values
    ddos = generate_traffic_batch(40, "ddos", seed=2)[FEATURE_COLUMNS].values
    X = np.vstack([normal, ddos])
    y = np.r_[np.zeros(len(normal)), np.ones(len(ddos))]
    return X, y


def test_data_schema_and_ranges():
    for regime in ("normal", "ddos", "black_friday"):
        df = generate_traffic_batch(100, regime)
        assert list(df[FEATURE_COLUMNS].columns) == FEATURE_COLUMNS
        assert not df[FEATURE_COLUMNS].isnull().any().any()
        assert df["error_4xx_5xx_ratio"].between(0, 1).all()


def test_detector_quality_on_labeled_holdout():
    X, y = _dataset()
    detector = UnsupervisedAnomalyDetector(n_estimators=120, contamination=0.09).fit(X)
    m = detector.evaluate_labeled(X, y)
    assert m["f1"] > 0.9
    assert m["false_positive_rate"] < 0.05


def test_unsupervised_metrics_are_reasonable():
    X, _ = _dataset()
    detector = UnsupervisedAnomalyDetector(n_estimators=120, contamination=0.09).fit(X)
    assert detector.evaluate(X)["silhouette_score"] > 0.25


def test_unseen_legitimate_surge_is_the_known_weakness():
    """A model trained without Black Friday flags it as anomalous: this is exactly what drift + CT must fix."""
    X, _ = _dataset()
    detector = UnsupervisedAnomalyDetector(n_estimators=120, contamination=0.09).fit(X)
    bf = generate_traffic_batch(200, "black_friday", seed=3)[FEATURE_COLUMNS].values
    assert detector.predict(bf)["is_anomaly"].mean() > 0.2


def test_retraining_with_surge_data_removes_false_positives():
    X, y = _dataset()
    bf = generate_traffic_batch(200, "black_friday", seed=3)[FEATURE_COLUMNS].values
    X2, y2 = np.vstack([X, bf]), np.r_[y, np.zeros(len(bf))]
    detector = UnsupervisedAnomalyDetector(n_estimators=150, contamination=0.07).fit(X2)
    assert detector.evaluate_labeled(X2, y2)["false_positive_rate"] < 0.1
