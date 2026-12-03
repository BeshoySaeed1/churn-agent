"""Central settings. Change values here or with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).parent
DATA_CSV = ROOT / "data" / "Telco-Customer-Churn.csv"
DOCS_DIR = ROOT / "data" / "documents"
MODEL_PATH = ROOT / "artifacts" / "churn_model_plain.joblib"
CHROMA_DIR = ROOT / "artifacts" / "chroma_db"
CHROMA_COLLECTION = "retention_policies"
LOG_DIR = ROOT / "logs"

# Neo4j Aura Free is REQUIRED. No defaults on purpose: set these environment variables.
NEO4J_URI = os.getenv("NEO4J_URI", "")            # e.g. neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

MAX_ITERATIONS = 5
