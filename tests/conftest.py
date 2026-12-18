"""Test environment: always SQLite + local model files, never production services."""
import os

os.environ["DATABASE_URL"] = ""
os.environ["HF_TOKEN"] = ""
os.environ["HF_MODEL_REPO"] = ""
os.environ["GH_PAT"] = ""
os.environ["ADMIN_API_KEY"] = "test-key"
os.environ.setdefault("OPTUNA_TRIALS", "8")  # keep the first-run bootstrap fast
