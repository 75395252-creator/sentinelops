"""Feature store access layer (SQLite locally, PostgreSQL/Supabase in production)."""
import os

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

FEATURE_COLUMNS = [
    "requests_per_min",
    "avg_latency_ms",
    "payload_size_bytes",
    "error_4xx_5xx_ratio",
    "unique_endpoints_count",
    "user_agent_entropy",
]
# Regimes that carry a ground-truth label (ddos = attack, the others = legitimate traffic).
LABELED_REGIMES = ["normal", "ddos", "black_friday"]

os.makedirs("data", exist_ok=True)

raw_db_url = os.getenv("DATABASE_URL", "").strip()
if raw_db_url.startswith("postgres://"):
    raw_db_url = raw_db_url.replace("postgres://", "postgresql://", 1)

if not raw_db_url or "tu_password" in raw_db_url or "usuario" in raw_db_url:
    DATABASE_URL = "sqlite:///data/local_feature_store.db"
else:
    DATABASE_URL = raw_db_url

engine = create_engine(DATABASE_URL, pool_pre_ping=True)
_initialized = False


def init_db():
    """Create tables once per process."""
    global _initialized
    if _initialized:
        return
    pk_def = "INTEGER PRIMARY KEY AUTOINCREMENT" if DATABASE_URL.startswith("sqlite") else "SERIAL PRIMARY KEY"
    traffic_ddl = f"""
    CREATE TABLE IF NOT EXISTS traffic_logs (
        id {pk_def},
        requests_per_min FLOAT NOT NULL,
        avg_latency_ms FLOAT NOT NULL,
        payload_size_bytes FLOAT NOT NULL,
        error_4xx_5xx_ratio FLOAT NOT NULL,
        unique_endpoints_count INTEGER NOT NULL,
        user_agent_entropy FLOAT NOT NULL,
        traffic_regime VARCHAR(50) DEFAULT 'normal',
        anomaly_score FLOAT DEFAULT 0.0,
        is_anomaly INTEGER DEFAULT 0,
        rl_action VARCHAR(50) DEFAULT '0',
        reward FLOAT DEFAULT 0.0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """
    rl_ddl = """
    CREATE TABLE IF NOT EXISTS rl_state (
        model_version VARCHAR(100) PRIMARY KEY,
        payload TEXT NOT NULL,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """
    with engine.begin() as conn:
        conn.execute(text(traffic_ddl))
        conn.execute(text(rl_ddl))
    _initialized = True


def count_traffic_rows() -> int:
    init_db()
    with engine.begin() as conn:
        return int(conn.execute(text("SELECT COUNT(*) FROM traffic_logs")).scalar() or 0)


def insert_traffic_record(record: dict):
    insert_traffic_records([record])


def insert_traffic_records(records: list[dict]):
    if not records:
        return
    init_db()
    pd.DataFrame(records).to_sql("traffic_logs", engine, if_exists="append", index=False)


def fetch_recent_traffic(limit: int = 100) -> pd.DataFrame:
    init_db()
    return pd.read_sql(f"SELECT * FROM traffic_logs ORDER BY id DESC LIMIT {int(limit)}", engine)


def fetch_training_data(limit: int = 2500) -> pd.DataFrame:
    init_db()
    return pd.read_sql(f"SELECT * FROM traffic_logs ORDER BY id DESC LIMIT {int(limit)}", engine)


def save_rl_state(model_version: str, payload: str):
    """Portable upsert (DELETE + INSERT in one transaction) that works on SQLite and PostgreSQL."""
    init_db()
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM rl_state WHERE model_version = :v"), {"v": model_version})
        conn.execute(
            text("INSERT INTO rl_state (model_version, payload) VALUES (:v, :p)"),
            {"v": model_version, "p": payload},
        )


def load_rl_state(model_version: str) -> str | None:
    init_db()
    with engine.begin() as conn:
        row = conn.execute(
            text("SELECT payload FROM rl_state WHERE model_version = :v"), {"v": model_version}
        ).fetchone()
    return row[0] if row else None
