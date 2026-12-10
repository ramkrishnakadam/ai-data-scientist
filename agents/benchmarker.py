"""Agent 4: Benchmarker. Audits the Reviewer against public Kaggle notebooks and coaches it.
Stores only technique tags, scores, author and URL: never notebook source code. Never trains,
never edits the plan directly, never touches the Worker."""
from __future__ import annotations
import json, math, re, time
from pathlib import Path
from agents.common import TAG_ACTIONS, context_tags, load_json, plan_tags, save_json
from schemas import (BenchmarkReport, ChangeRequest, Lesson, Plan, ReferenceNotebook, ReviewerAudit,
                     ReviewerOutput, UserRequest, WorkerOutput)

TECHNIQUES = {
    "stratified_split": r"stratifiedkfold|stratify\s*=|stratifiedshufflesplit|stratifiedgroupkfold",
    "kfold_cv": r"\bkfold\b|cross_val_score|cross_validate|cv\s*=\s*\d",
    "class_weights": r"class_weight|scale_pos_weight|is_unbalance|auto_class_weights",
    "resampling": r"smote|randomoversampler|randomundersampler|adasyn",
    "group_split": r"groupkfold|groupshufflesplit|stratifiedgroupkfold",
    "time_split": r"timeseriessplit|shuffle\s*=\s*false",
    "log_transform": r"np\.log1p|np\.log\(|boxcox|powertransformer|quantiletransformer",
    "ensemble": r"votingclassifier|votingregressor|stackingclassifier|stackingregressor|baggingclassifier|blend",
    "gradient_boosting": r"xgb|lightgbm|lgbm|catboost|gradientboosting|histgradientboosting",
    "hyperparameter_search": r"gridsearchcv|randomizedsearchcv|optuna|hyperopt|bayesianoptimization",
    "target_encoding": r"targetencoder|target_encod|category_encoders",
}
MODELS = {"logistic_regression": r"logisticregression", "random_forest": r"randomforest", "xgboost": r"xgb", "lightgbm": r"lightgbm|lgbm",
          "catboost": r"catboost", "svm": r"\bsvc\b|\bsvr\b|svm", "knn": r"kneighbors", "neural_network": r"mlpclassifier|mlpregressor|keras|torch",
          "decision_tree": r"decisiontree", "linear": r"linearregression|ridge|lasso"}
METRIC_ALIASES = {"f1": r"f1(?:[ _-]?score)?", "accuracy": r"accuracy", "roc_auc": r"roc[ _-]?auc|\bauc\b", "r2": r"r2|r\^2|r-squared",
                  "rmse": r"rmse|root mean squared error", "mae": r"\bmae\b|mean absolute error", "precision": r"precision", "recall": r"recall",
                  "silhouette": r"silhouette", "f1_macro": r"f1[ _-]?macro|macro f1"}
SPLIT_TAGS = ["time_split", "group_split", "stratified_split", "kfold_cv"]


def notebook_text(d: Path) -> tuple[str, str]:
    code, outs = [], []
    for f in sorted(d.rglob("*")):
        if f.suffix == ".ipynb":
            try:
                nb = json.loads(f.read_text())
            except Exception:
                continue
            for c in nb.get("cells", []):
                if c.get("cell_type") == "code":
                    code.append("".join(c.get("source", [])))
                    for o in c.get("outputs", []):
                        txt = o.get("text") or o.get("data", {}).get("text/plain") or []
                        outs.append("".join(txt) if isinstance(txt, list) else str(txt))
        elif f.suffix in (".py", ".r", ".R"):
            code.append(f.read_text(errors="ignore"))
    return "\n".join(code).lower(), "\n".join(outs).lower()


def extract_score(outputs: str, metric: str, higher_is_better: bool):
    pat = METRIC_ALIASES.get(metric)
    if not pat: return None
    vals = [float(m.group(1)) for m in re.finditer(rf"(?:{pat})\W{{0,25}}?(-?\d+\.\d+)", outputs)]
    vals = [v for v in vals if (0 <= v <= 1 if metric not in ("rmse", "mae", "davies_bouldin") else v >= 0)]
    if not vals: return None
    return max(vals) if higher_is_better else min(vals)


def analyze(d: Path, metric: str, hib: bool) -> dict:
    code, outs = notebook_text(d)
    return {"techniques": sorted(t for t, p in TECHNIQUES.items() if re.search(p, code)),
            "models": sorted(m for m, p in MODELS.items() if re.search(p, code)),
            "score": extract_score(outs, metric, hib)}


class Benchmarker:
    def __init__(self, cfg: dict, knowledge_dir: str, kaggle=None):
        self.cfg, self.kdir = cfg, Path(knowledge_dir)
        self.kaggle = kaggle   # injected kaggle_tools module (Planner and Benchmarker only)
        self.last_merge = {"added": [], "updated": [], "promoted": []}
        self.kb_path, self.lessons_path = self.kdir / "kaggle_knowledge_base.json", self.kdir / "reviewer_lessons.json"

    def run(self, req: UserRequest, plan: Plan, w: WorkerOutput, pre: ReviewerOutput, profile: dict, n_notebooks: int = 5) -> BenchmarkReport:
        rep = BenchmarkReport(iteration=plan.iteration)
        self.last_merge = {"added": [], "updated": [], "promoted": []}
        self._defaults(rep, plan, w, pre)   # offline: works even when Kaggle is unavailable
        slug = req.benchmark_slug or (req.kaggle_dataset if req.kaggle_dataset and "/" in req.kaggle_dataset else None)
        if not slug:
            rep.status = "skipped"; rep.notes.append("No Kaggle dataset slug known; pass --benchmark-slug to enable benchmarking"); return rep
        kt = self.kaggle
        if kt is None:
            from tools import kaggle_tools as kt
        try:
            rows = kt.list_notebooks(slug, sort_by="voteCount", top=n_notebooks)
        except Exception as e:  # missing credentials, rules not accepted, network
            rep.status = "skipped"; rep.notes.append(f"{type(e).__name__}: {e}"); return rep
        if not rows:
            rep.status = "no_notebooks"; rep.notes.append(f"No public notebooks found for {slug}"); return rep
        refs = []
        for r in rows:
            ref = r.get("ref") or r.get("kernelRef") or ""
            if not ref: continue
            try:
                d = kt.pull_notebook(ref, str(Path(self.cfg["cache_dir"]) / "notebooks"))
            except Exception as e:
                rep.notes.append(f"Could not pull {ref}: {e}"); continue
            a = analyze(Path(d), plan.primary_metric, plan.higher_is_better)
            refs.append(ReferenceNotebook(ref=ref, title=r.get("title", ""), author=ref.split("/")[0], url=f"https://www.kaggle.com/code/{ref}",
                                          score=a["score"], techniques=a["techniques"], models=a["models"]))
        rep.reference_notebooks = refs
        if len(refs) < 1:
            rep.status = "no_notebooks"; return rep
        self._compare(rep, plan, pre, req, refs)
        self._store_kb(slug, plan, refs)
        rep.lessons = self._make_lessons(rep, plan, profile, refs)
        self._merge_lessons(rep.lessons)
        return rep

    def _compare(self, rep: BenchmarkReport, plan: Plan, pre: ReviewerOutput, req: UserRequest, refs):
        scores = [r.score for r in refs if r.score is not None]
        team = pre.cv_metric if pre.cv_metric is not None else pre.validation_metric; rep.team_score = team
        hib = plan.higher_is_better
        if scores:
            rep.reference_score_range = (min(scores), max(scores))
            if team is not None:
                worse = sum(1 for s in scores if (team >= s if hib else team <= s))
                rep.team_percentile = 100.0 * worse / len(scores)
        else:
            rep.notes.append("No comparable scores could be parsed from notebook outputs; technique comparison only")
        n = len(refs); need = 2 if n >= 2 else 1
        counts: dict[str, int] = {}
        for r in refs:
            for t in r.techniques: counts[t] = counts.get(t, 0) + 1
        mine = plan_tags(plan)
        rep.techniques_missed = sorted(t for t, c in counts.items() if c >= need and t not in mine)
        rep.techniques_unique_to_team = sorted(t for t in mine if t not in counts and t in TECHNIQUES)
        consensus = [t for t in SPLIT_TAGS if counts.get(t, 0) >= need]
        rep.split_matches_consensus = (not consensus) or any(t in mine for t in consensus)
        # audit the Reviewer
        a = ReviewerAudit()
        if pre.meets_criteria and rep.techniques_missed and rep.team_percentile is not None and rep.team_percentile < 25:
            a.false_approval = True
            a.notes.append(f"Reviewer's pre-review met the criteria, but the team sits at percentile {rep.team_percentile:.0f} and misses {rep.techniques_missed}")
        if not pre.meets_criteria and req.threshold is not None and rep.reference_score_range:
            best = rep.reference_score_range[1] if hib else rep.reference_score_range[0]
            if (hib and best < req.threshold) or (not hib and best > req.threshold):
                a.false_rejection = True
                a.notes.append(f"Threshold {req.threshold} exceeds the best reference notebook score ({best:.3f}); consider whether it is realistic")
        rep.reviewer_audit = a
        rep.recommended_changes_for_planner = [
            ChangeRequest(action=TAG_ACTIONS[t], detail=f"{sum(1 for r in refs if t in r.techniques)} of {n} top notebooks use {t.replace('_', ' ')}", source="benchmarker")
            for t in rep.techniques_missed if t in TAG_ACTIONS]

    def _defaults(self, rep: BenchmarkReport, plan: Plan, w: WorkerOutput, pre: ReviewerOutput):
        """Compare the team's CV score with untuned default models run by the Worker on the identical rows and preprocessing.
        Needs no network, so it works even when no Kaggle notebook yields a score."""
        refs = [b for b in w.reference_baselines if b.get("cv_dev_mean") is not None]
        rep.default_baselines = refs
        if not refs or pre.cv_metric is None: return
        hib = plan.higher_is_better; sgn = 1 if hib else -1
        real = [b for b in refs if b["name"] != "baseline"] or refs
        best = max(real, key=lambda b: sgn * b["cv_dev_mean"])
        rep.margin_over_best_default = float(sgn * (pre.cv_metric - best["cv_dev_mean"]))
        best_model = next((r for r in w.results if r.name == pre.best_model), None)
        se = ((best_model.cv_dev_std or 0) / max(best_model.cv_dev_n or 1, 1) ** 0.5) if best_model else 0.0
        rep.beats_default_baselines = rep.margin_over_best_default > se
        rep.notes.append(f"Best untuned default is {best['name']} (CV {plan.primary_metric} {best['cv_dev_mean']:.4f}); team CV {pre.cv_metric:.4f}, "
                         f"margin {rep.margin_over_best_default:+.4f} ({'clearly beats' if rep.beats_default_baselines else 'does not clearly beat'} defaults)")

    def _store_kb(self, slug, plan, refs):
        kb = load_json(self.kb_path, {})
        key = f"{slug}::{plan.problem_type.value}"
        kb[key] = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "notebooks": [r.model_dump() for r in refs]}
        save_json(self.kb_path, kb)

    def _make_lessons(self, rep: BenchmarkReport, plan: Plan, profile: dict, refs) -> list[Lesson]:
        ctx = context_tags(profile, plan); out = []
        for t in rep.techniques_missed:
            if t not in TAG_ACTIONS: continue
            ev = [r.ref for r in refs if t in r.techniques]
            aw: dict = {"problem_type": [plan.problem_type.value]}
            if t == "class_weights": aw["imbalanced"] = True
            if t == "time_split": aw["has_datetime"] = True
            if t == "group_split": aw["has_entity"] = True
            if t == "stratified_split": aw["problem_type"] = ["binary_classification", "multiclass_classification"]
            if t in ("class_weights", "stratified_split") and not ctx["imbalanced"]: continue  # only meaningful on imbalanced data
            ctxdesc = " ".join(k.replace("_", " ") for k, v in aw.items() if v is True) or aw["problem_type"][0].replace("_", " ")
            lid = f"{t}:{'+'.join(sorted(k for k, v in aw.items() if v is True)) or 'general'}:{plan.problem_type.value}"
            out.append(Lesson(id=lid, rule=f"On {ctxdesc} tabular data, top notebooks use {t.replace('_', ' ')}; check the plan includes it.",
                              evidence=ev, confidence=round(len(ev) / len(refs), 2),
                              status="standing" if len(ev) >= self.cfg["min_lesson_citations"] else "candidate",
                              applies_when=aw, expects=t, action=TAG_ACTIONS[t]))
        return out

    def _merge_lessons(self, new: list[Lesson]):
        cur = {l["id"]: l for l in load_json(self.lessons_path, [])}
        self.last_merge = {"added": [], "updated": [], "promoted": []}
        for l in new:
            if l.id in cur:   # dedupe: union evidence, re-evaluate promotion
                was = cur[l.id]["status"]
                ev = sorted(set(cur[l.id]["evidence"]) | set(l.evidence))
                self.last_merge["updated"].append(l.id)
                if was == "candidate" and len(ev) >= self.cfg["min_lesson_citations"]: self.last_merge["promoted"].append(l.id)
                cur[l.id].update(evidence=ev, confidence=max(cur[l.id]["confidence"], l.confidence),
                                 status="standing" if len(ev) >= self.cfg["min_lesson_citations"] else "candidate")
            else:
                cur[l.id] = l.model_dump(); self.last_merge["added"].append(l.id)
        save_json(self.lessons_path, list(cur.values()))
