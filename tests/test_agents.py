import json
from pathlib import Path
import pandas as pd
from agents.benchmarker import Benchmarker, extract_score, analyze
from agents.planner import Planner
from agents.reviewer import Reviewer
from schemas import ChangeRequest, UserRequest, Lesson
from tools.profile_dataset import profile_dataset
from conftest import FakeKaggle


def _plan(cfg, csv, **kw):
    df = pd.read_csv(csv); pr = profile_dataset(df, "churn")
    req = UserRequest(user_goal="predict churn", target_column="churn", metric="f1", threshold=0.8)
    return Planner(cfg), req, df, pr, Planner(cfg).create_plan(req, df, pr, "churn")


def test_planner_classifies_and_justifies(cfg, churn_csv):
    _, _, _, _, plan = _plan(cfg, churn_csv)
    assert plan.problem_type.value == "binary_classification" and plan.split_strategy.type == "stratified" and plan.split_strategy.justification


def test_planner_addresses_every_change_request(cfg, churn_csv):
    pl, _, df, pr, plan = _plan(cfg, churn_csv)
    new = pl.revise(plan, [ChangeRequest(action="add_class_weights", detail="x"), ChangeRequest(action="use_stratified_split", detail="y"),
                           ChangeRequest(action="bogus", detail="z")], pr, df)
    assert len(new.changes_from_previous_plan) == 3 and new.class_weight_balanced
    assert "declined" in new.changes_from_previous_plan[1] and "declined" in new.changes_from_previous_plan[2]


def test_extract_score():
    assert extract_score("test accuracy: 0.8123\nf1 score = 0.77", "f1", True) == 0.77


def test_benchmarker_creates_lessons_and_reviewer_uses_them(cfg, churn_csv, tmp_path):
    from graph import run
    kg = FakeKaggle(tmp_path / "nbs")
    cfg["max_iterations"] = 3
    req = UserRequest(dataset_path=churn_csv, target_column="churn", user_goal="predict churn", metric="f1", threshold=0.5,
                      max_iterations=3, benchmark_slug="fake/dataset")
    # run 1: benchmarker adds lessons (class weights is not "missed" for this plan only if absent)
    s1 = run(req, cfg, kaggle=kg, log=lambda *_: None)
    assert len(s1.history[0].benchmark.reference_notebooks) == 3
    lessons = json.loads((Path(cfg["knowledge_dir"]) / "reviewer_lessons.json").read_text())
    assert lessons, "Benchmarker should have added at least one lesson"
    assert all(len(l["evidence"]) >= 2 for l in lessons if l["status"] == "standing")
    assert (Path(cfg["knowledge_dir"]) / "kaggle_knowledge_base.json").stat().st_size > 5
    # run 2: Reviewer applies the standing lesson (plan lacks the technique, so it raises a lesson-sourced change request)
    ids = {l["id"] for l in lessons if l["status"] == "standing"}
    s2 = run(req, cfg, kaggle=None if False else FakeKaggle(tmp_path / "nbs"), log=lambda *_: None)
    used = set(s2.history[0].review_pre.lessons_applied)
    assert ids & used, f"Reviewer should apply standing lessons {ids}"


def test_end_to_end_approval_and_single_holdout(cfg, churn_csv):
    from graph import run
    req = UserRequest(dataset_path=churn_csv, target_column="churn", user_goal="predict churn", metric="f1", threshold=0.5, max_iterations=3)
    s = run(req, cfg, log=lambda *_: None)
    assert s.final_verdict.value == "APPROVED"
    run_dir = Path(s.run_dir)
    assert (run_dir / "report.md").exists() and (run_dir / "run_history.json").exists() and (run_dir / "final" / "model_pipeline.joblib").exists()
    evals = [json.loads(l) for l in (run_dir / "holdout_evaluations.jsonl").read_text().splitlines()]
    assert len(evals) == len({e["iteration"] for e in evals})
    names = {r.name for r in s.history[0].worker.results}
    assert "baseline" in names and len(names - {"baseline"}) >= 3


def test_each_agent_writes_artifacts_and_changes_per_iteration(cfg, churn_csv, tmp_path):
    from graph import run
    req = UserRequest(dataset_path=churn_csv, target_column="churn", user_goal="predict churn", metric="f1", threshold=0.99,
                      max_iterations=2, benchmark_slug="fake/dataset")
    s = run(req, cfg, kaggle=FakeKaggle(tmp_path / "nbs"), log=lambda *_: None)
    rd = Path(s.run_dir)
    for i in range(1, len(s.history) + 1):
        for agent, files in {"planner": ["plan.json", "changes.md"], "worker": ["results.json", "model_comparison.csv", "changes.md"],
                             "reviewer": ["pre_review.json", "final_review.json", "changes.md"],
                             "benchmarker": ["benchmark_report.json", "lessons_added.json", "changes.md"]}.items():
            for f in files: assert (rd / f"iter_{i}" / agent / f).exists(), (i, agent, f)
        assert (rd / f"iter_{i}" / "SUMMARY.md").exists()
    assert (rd / "CHANGELOG.md").exists() and (rd / "manifest.json").exists()
    if len(s.history) > 1:
        assert "Changes made in response" in (rd / "iter_2" / "planner" / "changes.md").read_text()


def test_run_folder_contains_project_name(cfg, churn_csv):
    from graph import run
    req = UserRequest(dataset_path=churn_csv, target_column="churn", user_goal="x", metric="f1", threshold=0.5, max_iterations=1, project_name="My Churn Project")
    s = run(req, cfg, log=lambda *_: None)
    assert Path(s.run_dir).name.startswith("My-Churn-Project_")
    s2 = run(req.model_copy(update={"project_name": None}), cfg, log=lambda *_: None)
    assert Path(s2.run_dir).name.startswith("churn_")


def test_every_iteration_gets_a_filled_template_notebook(cfg, churn_csv):
    import json
    from graph import run
    req = UserRequest(dataset_path=churn_csv, target_column="churn", user_goal="predict churn", metric="f1", threshold=0.99, max_iterations=2,
                      business_context="Acme wants fewer churners.")
    s = run(req, cfg, log=lambda *_: None)
    for rec in s.history:
        p = Path(s.run_dir) / f"iter_{rec.iteration}" / f"iteration_{rec.iteration}_notebook.ipynb"
        nb = json.loads(p.read_text())
        heads = [("".join(c["source"])).split("\n")[0] for c in nb["cells"] if c["cell_type"] == "markdown"]
        for h in ["# **Problem Statement**", "## **Business Context**", "## **Data Dictionary**", "# **Data Overview**", "# **Exploratory Data Analysis**", "## Univariate Analysis",
                  "## Bivariate Analysis", "# **Model Building**", "# **Hyperparameter Tuning**", "# **Final Model Selection**", "# **Business Insights and Recommendations**"]:
            assert h in " ".join(x if x.startswith("#") else "" for x in heads) or any(h in x for x in heads), h
        assert not any(o["output_type"] == "error" for c in nb["cells"] if c["cell_type"] == "code" for o in c["outputs"])
        assert any("image/png" in o.get("data", {}) for c in nb["cells"] if c["cell_type"] == "code" for o in c["outputs"])
        assert "Acme wants fewer churners." in "".join("".join(c["source"]) for c in nb["cells"][:4])
    assert (Path(s.run_dir) / "final_notebook.ipynb").exists()


def test_regression_notebook(cfg, tmp_path):
    import json
    import numpy as np
    from graph import run
    rng = np.random.RandomState(0); n = 600
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.exponential(size=n), "c": rng.choice(["x", "y", "z"], n)})
    df["price"] = 3 * df.a + df.b + (df.c == "x") * 2 + rng.normal(scale=0.3, size=n)
    p = tmp_path / "reg.csv"; df.to_csv(p, index=False)
    s = run(UserRequest(dataset_path=str(p), target_column="price", user_goal="predict price", metric="r2", threshold=0.8, max_iterations=1), cfg, log=lambda *_: None)
    nb = json.loads((Path(s.run_dir) / "iter_1" / "iteration_1_notebook.ipynb").read_text())
    assert not any(o["output_type"] == "error" for c in nb["cells"] if c["cell_type"] == "code" for o in c["outputs"])


def test_notebook_reproduces_worker_metrics_exactly(cfg, churn_csv):
    import iteration_notebook as I
    from graph import run
    req = UserRequest(dataset_path=churn_csv, target_column="churn", user_goal="predict churn", metric="f1", threshold=0.99, max_iterations=1)
    s = run(req, cfg, log=lambda *_: None)
    rec = s.history[0]
    I.build(s, rec, None, Path(s.run_dir), cfg, Path(s.run_dir) / "check.ipynb")
    ns = I.LAST_NS
    for r in rec.worker.results:
        if r.error or r.name == "baseline": continue
        key = f"{I.SHORT[r.name]}_tuned_valid_perf"
        assert abs(ns[key]["F1"].iat[0] - r.metrics["f1"]) < 1e-9, (r.name, ns[key]["F1"].iat[0], r.metrics["f1"])


def test_cv_scoring_and_default_baselines_reach_every_agent(cfg, churn_csv):
    from graph import run
    st = run(UserRequest(dataset_path=churn_csv, target_column="churn", user_goal="predict churn", metric="f1", threshold=0.99, max_iterations=1), cfg, kaggle=None, log=lambda *_: None)
    rec = st.history[0]; w = rec.worker
    tuned = [r for r in w.results if r.name != "baseline" and r.error is None]
    assert tuned and all(r.cv_dev_mean is not None and r.cv_dev_n and r.cv_dev_n >= cfg["cv_dev_folds"] for r in tuned)
    # every non-holdout row is scored: n = folds * repeats
    assert tuned[0].cv_dev_n == cfg["cv_dev_folds"] * cfg["cv_dev_repeats"]
    names = {b["name"] for b in w.reference_baselines}
    assert {"baseline", "logistic_regression", "random_forest", "gradient_boosting"} <= names
    assert all("cv_dev_mean" in b for b in w.reference_baselines)
    # Reviewer picks by CV and records it; Benchmarker compares with the defaults without needing Kaggle
    best = next(r for r in w.results if r.name == rec.review_pre.best_model)
    assert rec.review_pre.cv_metric == best.cv_dev_mean
    assert rec.benchmark.default_baselines and rec.benchmark.margin_over_best_default is not None
    assert any(f.check == "beats_defaults" for f in rec.review_pre.findings)
    assert "Untuned default models" in (Path(st.run_dir) / "iter_1/worker/changes.md").read_text()


def _people_csv(tmp_path):
    import numpy as np
    rng = np.random.RandomState(1); n = 1200
    title = rng.choice(["Mr", "Mrs", "Miss", "Master"], n, p=[.5, .2, .25, .05])
    y = (rng.rand(n) < pd.Series(title).map({"Mr": .15, "Mrs": .7, "Miss": .65, "Master": .6}).values).astype(int)
    df = pd.DataFrame({"Name": [f"Smith{i}, {t}. John" for i, t in enumerate(title)], "age": rng.randint(1, 80, n).astype(float),
                       "sib": rng.choice([0, 0, 0, 0, 0, 0, 1, 2, 3, 4], n), "par": rng.choice([0, 0, 0, 0, 0, 0, 1, 2, 3, 5], n),
                       "code": np.where(rng.rand(n) < .7, None, [f"{c}{rng.randint(1, 99)}" for c in rng.choice(list("ABCD"), n)]), "survived": y})
    p = tmp_path / "people.csv"; df.to_csv(p, index=False); return str(p), df


def test_feature_engineering_planner_rules_and_exact_notebook(cfg, tmp_path, monkeypatch):
    import iteration_notebook as I
    from agents.planner import Planner
    from graph import run
    path, df = _people_csv(tmp_path)
    pl = Planner(cfg); req = UserRequest(dataset_path=path, target_column="survived", user_goal="predict survival", metric="accuracy", max_iterations=1)
    plan = pl.create_plan(req, df, profile_dataset(df, "survived"), "survived")
    msg = pl._engineer(plan, profile_dataset(df, "survived"), df)
    kinds = {e.kind: e for e in plan.engineered_features}
    assert kinds["title"].sources == ["Name"] and kinds["prefix"].sources == ["code"] and kinds["missing_flag"].sources == ["code"]
    assert set(kinds["count_total"].sources) == {"sib", "par"}, msg
    assert "declined" in pl._engineer(plan, profile_dataset(df, "survived"), df)      # only once
    # the same plan, applied from iteration 1, must reach the Worker, the pipeline and the notebook identically
    orig = Planner.create_plan
    def with_fe(self, req_, df_, prof, tgt):
        p = orig(self, req_, df_, prof, tgt); self._engineer(p, prof, df_); return p
    monkeypatch.setattr(Planner, "create_plan", with_fe)
    s = run(req, cfg, log=lambda *_: None); rec = s.history[0]
    assert rec.plan.engineered_features and not rec.worker.errors
    assert all(r.error is None for r in rec.worker.results)
    I.build(s, rec, None, Path(s.run_dir), cfg, Path(s.run_dir) / "check.ipynb")
    for r in rec.worker.results:
        if r.name == "baseline" or r.error: continue
        assert abs(I.LAST_NS[f"{I.SHORT[r.name]}_tuned_valid_perf"]["Accuracy"].iat[0] - r.metrics["accuracy"]) < 1e-9, r.name
    # the title carries the signal, so the engineered pipeline must clearly beat a title-blind model
    assert max(r.metrics["accuracy"] for r in rec.worker.results if r.name != "baseline") > 0.62
