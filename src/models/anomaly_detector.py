import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import davies_bouldin_score, f1_score, precision_score, recall_score, silhouette_score
from sklearn.preprocessing import StandardScaler


class UnsupervisedAnomalyDetector:
    """Isolation Forest (unsupervised) + PCA (2D projection for visualisation)."""

    def __init__(self, n_estimators: int = 150, contamination: float = 0.06, max_samples: float = 0.8, random_state: int = 42):
        self.scaler = StandardScaler()
        self.iso_forest = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=-1,
        )
        self.pca = PCA(n_components=2, random_state=random_state)

    def fit(self, X: np.ndarray):
        X_scaled = self.scaler.fit_transform(X)
        self.iso_forest.fit(X_scaled)
        self.pca.fit(X_scaled)
        return self

    def predict(self, X: np.ndarray) -> dict:
        X_scaled = self.scaler.transform(X)
        raw_preds = self.iso_forest.predict(X_scaled)
        coords_2d = self.pca.transform(X_scaled)
        return {
            "is_anomaly": np.where(raw_preds == -1, 1, 0),
            "anomaly_score": -self.iso_forest.decision_function(X_scaled),  # > 0 means anomalous
            "pc1": coords_2d[:, 0],
            "pc2": coords_2d[:, 1],
        }

    def evaluate(self, X: np.ndarray) -> dict:
        """Unsupervised cluster-quality metrics (complementary; computed on the model's own labels)."""
        X_scaled = self.scaler.transform(X)
        preds = self.iso_forest.predict(X_scaled)
        if len(np.unique(preds)) < 2:
            return {"silhouette_score": -1.0, "davies_bouldin": 10.0}
        return {
            "silhouette_score": float(silhouette_score(X_scaled, preds)),
            "davies_bouldin": float(davies_bouldin_score(X_scaled, preds)),
        }

    def evaluate_labeled(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Ground-truth metrics. Labels are used ONLY to validate; the model itself never sees them.

        y = 1 for attacks, 0 for legitimate traffic (including legitimate traffic spikes).
        """
        y = np.asarray(y)
        pred = self.predict(X)["is_anomaly"]
        legit = y == 0
        return {
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "false_positive_rate": float(pred[legit].mean()) if legit.any() else 0.0,
        }
