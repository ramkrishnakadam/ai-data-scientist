import sys, json
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from graph import load_config


@pytest.fixture
def cfg(tmp_path):
    c = load_config(str(Path(__file__).resolve().parent.parent / "config.yaml"))
    c.update(runs_dir=str(tmp_path / "runs"), cache_dir=str(tmp_path / "data"), knowledge_dir=str(tmp_path / "knowledge"), search_iterations=3, worker_timeout_seconds=300, cv_dev_repeats=1, llm_backend="none")
    return c


@pytest.fixture
def churn_csv(tmp_path):
    from sklearn.datasets import make_classification
    X, y = make_classification(1500, 8, n_informative=5, weights=[0.85], random_state=0, flip_y=0.02)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(8)])
    df["plan"] = np.random.RandomState(0).choice(["a", "b", "c"], 1500); df["churn"] = np.where(y == 1, "Yes", "No")
    p = tmp_path / "churn.csv"; df.to_csv(p, index=False); return str(p)


class FakeKaggle:
    """Stands in for tools.kaggle_tools: serves three notebooks that use stratified CV + class weights."""
    def __init__(self, root: Path): self.root = root
    def list_notebooks(self, slug, sort_by="voteCount", top=10):
        return [{"ref": f"author{i}/nb{i}", "title": f"NB {i}"} for i in range(3)]
    def pull_notebook(self, ref, dest="x"):
        d = self.root / ref.replace("/", "__"); d.mkdir(parents=True, exist_ok=True)
        src = ["from sklearn.model_selection import StratifiedKFold\n", "RandomForestClassifier(class_weight='balanced')\n", "import xgboost as xgb\n"]
        nb = {"cells": [{"cell_type": "code", "source": src, "outputs": [{"text": ["F1 score: 0.8%d\n" % (3 + int(ref[6]))]}]}]}
        (d / "nb.ipynb").write_text(json.dumps(nb)); return d
