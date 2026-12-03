"""Run once: train model, build the Chroma index and the Neo4j graph. Needs Neo4j Aura Free (NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD env vars)."""
import os
os.environ.setdefault("MPLBACKEND", "Agg")  # no plot window during setup
from tools import graph_tool, vector_tool

# preprocessing.py and train_model.py are plain scripts: run them one after the other in the same namespace
ns = {}
for script in ("preprocessing.py", "train_model.py"):
    exec(compile(open(script, encoding="utf-8").read(), script, "exec"), ns)
print("chroma chunks:", vector_tool.build_index())
print("graph:", graph_tool.setup_graph())
