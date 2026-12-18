"""Synthetic traffic generator and Feature Store seeding."""
import numpy as np
import pandas as pd

from src.data.database import FEATURE_COLUMNS, count_traffic_rows, engine, init_db


def generate_traffic_batch(n_samples: int = 1000, regime: str = "normal", seed: int | None = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    if regime == "normal":
        data = {
            "requests_per_min": rng.normal(45, 10, n_samples).clip(5, 90),
            "avg_latency_ms": rng.normal(120, 25, n_samples).clip(30, 250),
            "payload_size_bytes": rng.normal(2048, 500, n_samples).clip(200, 5000),
            "error_4xx_5xx_ratio": rng.beta(1.5, 40, n_samples).clip(0, 0.15),
            "unique_endpoints_count": rng.integers(1, 8, n_samples),
            "user_agent_entropy": rng.normal(3.8, 0.3, n_samples).clip(2.5, 4.8),
        }
    elif regime == "ddos":
        data = {
            "requests_per_min": rng.normal(420, 60, n_samples).clip(250, 800),
            "avg_latency_ms": rng.normal(850, 150, n_samples).clip(400, 2000),
            "payload_size_bytes": rng.normal(120, 40, n_samples).clip(20, 300),
            "error_4xx_5xx_ratio": rng.beta(15, 5, n_samples).clip(0.4, 0.98),
            "unique_endpoints_count": rng.integers(15, 45, n_samples),
            "user_agent_entropy": rng.normal(1.2, 0.4, n_samples).clip(0.1, 2.2),
        }
    elif regime == "black_friday":
        # Massive LEGITIMATE traffic: the distribution shifts (drift) but it is not an attack.
        data = {
            "requests_per_min": rng.normal(185, 25, n_samples).clip(110, 260),
            "avg_latency_ms": rng.normal(210, 40, n_samples).clip(90, 350),
            "payload_size_bytes": rng.normal(4800, 800, n_samples).clip(2500, 8000),
            "error_4xx_5xx_ratio": rng.beta(2, 35, n_samples).clip(0, 0.18),
            "unique_endpoints_count": rng.integers(4, 14, n_samples),
            "user_agent_entropy": rng.normal(4.1, 0.25, n_samples).clip(3.2, 4.9),
        }
    else:
        raise ValueError(f"Unknown regime: {regime}")

    df = pd.DataFrame(data)
    df["traffic_regime"] = regime
    return df


def seed_database(force: bool = False) -> bool:
    """Seed the Feature Store with 950 normal + 50 DDoS rows. Idempotent unless force=True."""
    init_db()
    if count_traffic_rows() > 0 and not force:
        print("Feature Store already contains data; skipping seed (use force=True to override).")
        return False

    normal_df = generate_traffic_batch(950, regime="normal", seed=42)
    attack_df = generate_traffic_batch(50, regime="ddos", seed=99)
    # Shuffled so that the most recent rows (used as the live drift window) are representative.
    full_df = pd.concat([normal_df, attack_df], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

    # Drift reference = legitimate traffic only (what the system should consider "normal").
    full_df[full_df["traffic_regime"] == "normal"][FEATURE_COLUMNS].to_parquet(
        "data/reference_traffic.parquet", index=False
    )
    full_df[FEATURE_COLUMNS + ["traffic_regime"]].to_sql("traffic_logs", engine, if_exists="append", index=False)
    print("Reference parquet and Feature Store seeded with 1,000 records.")
    return True


if __name__ == "__main__":
    seed_database()
