"""One script that runs everything: python run_all.py
Steps: create .venv, install requirements, preprocess + train, build Chroma,
build the Neo4j graph (only if the NEO4J_* env vars exist), run the tests."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
VENV = ROOT / ".venv"
# the python executable inside the venv (Windows and Linux/Mac use different folders)
PY = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
env = dict(os.environ, MPLBACKEND="Agg")  # no plot window


def step(title, cmd):
    print(f"\n=== {title} ===", flush=True)
    code = subprocess.run(cmd, env=env).returncode
    print(f"--- {title}: {'OK' if code == 0 else 'FAILED (exit code %d)' % code}", flush=True)
    return code


# 1. virtual environment
if not PY.exists():
    if step("1. Create virtual environment", [sys.executable, "-m", "venv", str(VENV)]) != 0:
        sys.exit("Could not create the venv.")
else:
    print("\n=== 1. Virtual environment already exists, reusing it ===")

# 2. install requirements
if step("2. Install requirements", [str(PY), "-m", "pip", "install", "-q", "-r", "requirements.txt"]) != 0:
    sys.exit("pip install failed. Fix the error above and run again.")

# 3. preprocessing + training (plain scripts, run together in one namespace)
train_code = (
    "ns = {}\n"
    "for s in ('preprocessing.py', 'train_model.py'):\n"
    "    exec(compile(open(s, encoding='utf-8').read(), s, 'exec'), ns)\n"
)
if step("3. Preprocessing + training", [str(PY), "-c", train_code]) != 0:
    sys.exit("Training failed.")

# 4. Chroma index
step("4. Build Chroma index", [str(PY), "-c", "from tools import vector_tool; print('chunks:', vector_tool.build_index())"])

# 5. Neo4j graph, only when the connection settings exist
needed = ["NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"]
missing = [n for n in needed if not os.environ.get(n)]
if missing:
    print("\n=== 5. Build Neo4j graph: SKIPPED ===")
    print("Missing environment variable(s): " + ", ".join(missing))
    print("Set them (see README) and run again to build the graph. Graph tests will fail until then.")
else:
    step("5. Build Neo4j graph", [str(PY), "-c", "from tools import graph_tool; print(graph_tool.setup_graph())"])

# 6. tests
step("6. Run tests", [str(PY), "tests/run_tests.py"])
print("\nAll steps finished. Read the summary at the end of the test output above.")
