"""LLM critic: guardrails are enforced in code, whatever the model returns."""
import json
from pathlib import Path
from agents.critic import Critic, apply_critique
from llm_client import LLMClient, NullLLM
from schemas import (ChangeRequest, Finding, ModelResult, Plan, ReviewerOutput, Severity, SplitStrategy, UserRequest,
                     Verdict, WorkerOutput)


class FakeLLM(LLMClient):
    available, model = True, "fake-llm"
    def __init__(self, *replies): self.replies, self.calls = list(replies), []
    def complete(self, system, prompt):
        self.calls.append(prompt)
        r = self.replies.pop(0)
        if isinstance(r, Exception): raise r
        return r if isinstance(r, str) else json.dumps(r)


def _inputs(findings=None, crs=None, meets=True):
    plan = Plan(iteration=1, problem_type="binary_classification", target="y", primary_metric="f1",
                split_strategy=SplitStrategy(type="stratified_kfold", justification="small data"), models=[], feature_plan=[])
    w = WorkerOutput(iteration=1, split_summary={}, results=[ModelResult(name="logistic_regression", metrics={"f1": 0.98})])
    pre = ReviewerOutput(iteration=1, verdict=Verdict.revise, meets_criteria=meets, best_model="logistic_regression",
                         findings=findings or [], change_requests=crs or [])
    req = UserRequest(user_goal="predict diagnosis", metric="f1", threshold=0.95)
    return req, plan, w, pre, {"n_rows": 569, "columns": {}}


def test_skipped_without_llm_and_pipeline_unchanged(cfg):
    req, plan, w, pre, prof = _inputs(crs=[ChangeRequest(action="engineer_features", detail="x")])
    rec = Critic(cfg, NullLLM()).run(req, plan, w, pre, prof)
    assert rec.status == "skipped"
    assert apply_critique(pre, rec) == pre


def test_disabled_by_config(cfg):
    cfg["llm_critic"] = False
    req, plan, w, pre, prof = _inputs()
    llm = FakeLLM({})
    assert Critic(cfg, llm).run(req, plan, w, pre, prof).status == "skipped" and not llm.calls


def test_critic_can_never_block(cfg):
    req, plan, w, pre, prof = _inputs()
    llm = FakeLLM({"concerns": [{"check": "recall", "severity": "critical", "evidence": "missed malignant cases"}]})
    rec = Critic(cfg, llm).run(req, plan, w, pre, prof)
    out = apply_critique(pre, rec)
    assert all(f.severity != Severity.critical for f in out.findings)
    assert out.findings[0].check == "llm_critic:recall" and out.findings[0].severity == Severity.warning
    assert any("capped" in r for r in rec.rejected)


def test_unknown_and_duplicate_actions_dropped(cfg):
    req, plan, w, pre, prof = _inputs(crs=[ChangeRequest(action="regularize", detail="gap")])
    llm = FakeLLM({"suggested_changes": [{"action": "approve_model", "detail": "ship it"},
                                         {"action": "regularize", "detail": "dup"},
                                         {"action": "add_class_weights", "detail": "imbalance"}]})
    rec = Critic(cfg, llm).run(req, plan, w, pre, prof)
    assert [c.action for c in rec.suggested_changes] == ["add_class_weights"]
    assert rec.suggested_changes[0].source == "llm_critic"
    out = apply_critique(pre, rec)
    assert [c.action for c in out.change_requests] == ["regularize", "add_class_weights"]


def test_cancel_rules(cfg):
    crs = [ChangeRequest(action="engineer_features", detail="title tokens"),
           ChangeRequest(action="drop_column", detail="leak", params={"column": "a"}),
           ChangeRequest(action="add_ensemble", detail="lesson", source="lesson:ensemble")]
    req, plan, w, pre, prof = _inputs(crs=crs)
    llm = FakeLLM({"cancel": [{"action": "engineer_features", "reason": "all-numeric data"},
                              {"action": "drop_column", "reason": "fine"},
                              {"action": "add_ensemble", "reason": "unneeded"},
                              {"action": "use_kfold", "reason": "not there"}]})
    rec = Critic(cfg, llm).run(req, plan, w, pre, prof)
    assert [k.action for k in rec.cancelled] == ["engineer_features"]
    assert len(rec.rejected) == 3
    out = apply_critique(pre, rec)
    assert [c.action for c in out.change_requests] == ["drop_column", "add_ensemble"]


def test_no_cancel_while_critical_open_or_goal_missed_with_nothing_left(cfg):
    crit = [Finding(check="split", severity=Severity.critical, evidence="x")]
    req, plan, w, pre, prof = _inputs(findings=crit, crs=[ChangeRequest(action="increase_search", detail="x")])
    rec = Critic(cfg, FakeLLM({"cancel": [{"action": "increase_search", "reason": "r"}]})).run(req, plan, w, pre, prof)
    assert not rec.cancelled
    req, plan, w, pre, prof = _inputs(crs=[ChangeRequest(action="increase_search", detail="x")], meets=False)
    rec = Critic(cfg, FakeLLM({"cancel": [{"action": "increase_search", "reason": "r"}]})).run(req, plan, w, pre, prof)
    assert not rec.cancelled and "nothing else" in rec.rejected[0]


def test_bad_json_retried_then_errors_without_failing(cfg):
    req, plan, w, pre, prof = _inputs()
    ok = Critic(cfg, FakeLLM("not json", {"domain_notes": "fine"})).run(req, plan, w, pre, prof)
    assert ok.status == "ok" and ok.domain_notes == "fine"
    bad = Critic(cfg, FakeLLM("x", "y", "z")).run(req, plan, w, pre, prof)
    assert bad.status == "error" and apply_critique(pre, bad) == pre
    api = Critic(cfg, FakeLLM(RuntimeError("timeout"))).run(req, plan, w, pre, prof)
    assert api.status == "error" and "timeout" in api.error


def test_prompt_never_contains_holdout(cfg, churn_csv):
    from graph import run
    llm = FakeLLM(*[{"concerns": [{"check": "note", "severity": "info", "evidence": "ok"}], "domain_notes": "n"}] * 10)
    req = UserRequest(user_goal="predict churn", dataset_path=churn_csv, target_column="churn", metric="f1", threshold=0.3, max_iterations=2)
    state = run(req, cfg, llm=llm, log=lambda *a: None)
    assert llm.calls and all("holdout_metrics" not in p and "holdout_evaluations" not in p for p in llm.calls)
    rec = state.history[0]
    assert rec.critique.status == "ok"
    assert Path(state.run_dir, "iter_1", "reviewer", "llm_critique.json").exists()
    assert "LLM critic (advisory)" in open(f"{state.run_dir}/report.md").read()
