"""Pydantic contracts for every agent message."""
from __future__ import annotations
from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class ProblemType(str, Enum):
    regression = "regression"
    binary = "binary_classification"
    multiclass = "multiclass_classification"
    clustering = "clustering"
    timeseries = "time_series_forecasting"


class UserRequest(BaseModel):
    dataset_path: Optional[str] = None
    kaggle_dataset: Optional[str] = None      # slug or plain-English topic
    target_column: Optional[str] = None
    user_goal: str
    metric: Optional[str] = None
    threshold: Optional[float] = None
    max_iterations: int = 5
    time_budget_minutes: Optional[float] = None
    business_context: Optional[str] = None   # markdown shown in the notebook's Problem Statement
    data_dictionary: Optional[str] = None    # markdown (or path to a .md file) shown as the Data Dictionary
    project_name: Optional[str] = None       # used in the run folder name; derived from the dataset if omitted
    benchmark_slug: Optional[str] = None     # Kaggle dataset slug to benchmark against (non-Kaggle data)


class SplitStrategy(BaseModel):
    type: Literal["random", "stratified", "time", "group", "kfold", "stratified_kfold"]
    parameters: dict[str, Any] = {}
    justification: str


class ColumnAction(BaseModel):
    column: str
    action: Literal["use", "drop"] = "use"
    imputation: Optional[str] = None          # median | mean | most_frequent | constant
    encoding: Optional[str] = None            # onehot | ordinal | target | none
    scaling: Optional[str] = None             # standard | none
    transform: Optional[str] = None           # log1p | none
    datetime_decompose: bool = False
    reason: str = ""


class EngineeredFeature(BaseModel):
    """A stateless, row-wise derived column (nothing is learned from data, so it cannot leak)."""
    name: str
    kind: Literal["missing_flag", "title", "prefix", "count_total"]
    sources: list[str]
    reason: str = ""


class ModelSpec(BaseModel):
    name: str
    hyperparameter_space: dict[str, list[Any]] = {}


class Plan(BaseModel):
    iteration: int = 1
    problem_type: ProblemType
    target: Optional[str]
    primary_metric: str
    secondary_metrics: list[str] = []
    higher_is_better: bool = True
    split_strategy: SplitStrategy
    holdout_fraction: float = 0.15
    feature_plan: list[ColumnAction]
    engineered_features: list[EngineeredFeature] = []
    models: list[ModelSpec]
    class_weight_balanced: bool = False
    group_column: Optional[str] = None
    time_column: Optional[str] = None
    leakage_warnings: list[str] = []
    rationale: str = ""
    changes_from_previous_plan: list[str] = []
    seed: int = 42
    search_iterations: Optional[int] = None


class ModelResult(BaseModel):
    name: str
    metrics: dict[str, float] = {}
    train_metrics: dict[str, float] = {}
    best_params: dict[str, Any] = {}
    cv_scores_mean: Optional[float] = None
    cv_scores_std: Optional[float] = None
    cv_dev_mean: Optional[float] = None   # repeated CV over all non-holdout rows, tuned params fixed
    cv_dev_std: Optional[float] = None
    cv_dev_n: Optional[int] = None
    train_time: float = 0.0
    artifact_path: Optional[str] = None
    feature_importances: dict[str, float] = {}
    diagnostics: dict[str, Any] = {}
    error: Optional[str] = None


class WorkerOutput(BaseModel):
    iteration: int
    split_summary: dict[str, Any]
    results: list[ModelResult]
    baseline_metrics: dict[str, float] = {}
    errors: list[str] = []
    warnings: list[str] = []
    dropped_rows: list[str] = []
    reference_baselines: list[dict[str, Any]] = []   # untuned default models, same preprocessing and scoring
    code_path: Optional[str] = None


class Severity(str, Enum):
    info = "info"
    warning = "warning"
    critical = "critical"


class Finding(BaseModel):
    check: str
    severity: Severity
    evidence: str


class ChangeRequest(BaseModel):
    action: str                    # machine-readable code the Planner understands
    detail: str                    # human-readable, specific
    source: str = "reviewer"       # reviewer | lesson:<id> | benchmarker
    params: dict[str, Any] = {}


class Verdict(str, Enum):
    approved = "APPROVED"
    revise = "REVISE"
    failed = "FAILED_MAX_ITERATIONS"


class ReviewerOutput(BaseModel):
    iteration: int
    verdict: Verdict
    meets_criteria: bool
    best_model: Optional[str] = None
    validation_metric: Optional[float] = None
    cv_metric: Optional[float] = None
    holdout_metrics: Optional[dict[str, float]] = None
    findings: list[Finding] = []
    change_requests: list[ChangeRequest] = []
    lessons_applied: list[str] = []
    benchmarker_ran: bool = False
    summary_for_user: str = ""


class ReferenceNotebook(BaseModel):
    ref: str
    title: str = ""
    author: str = ""
    url: str = ""
    score: Optional[float] = None
    techniques: list[str] = []
    models: list[str] = []


class Lesson(BaseModel):
    id: str
    rule: str
    evidence: list[str]            # notebook refs
    confidence: float
    status: Literal["candidate", "standing"] = "candidate"
    applies_when: dict[str, Any] = {}
    expects: str = ""              # technique tag the plan should contain
    action: str = ""               # change-request action code


class ReviewerAudit(BaseModel):
    false_approval: bool = False
    false_rejection: bool = False
    notes: list[str] = []


class BenchmarkReport(BaseModel):
    iteration: int
    status: Literal["ok", "skipped", "no_notebooks"] = "ok"
    reference_notebooks: list[ReferenceNotebook] = []
    reference_score_range: Optional[tuple[float, float]] = None
    team_score: Optional[float] = None
    team_percentile: Optional[float] = None
    default_baselines: list[dict[str, Any]] = []
    beats_default_baselines: Optional[bool] = None
    margin_over_best_default: Optional[float] = None
    techniques_missed: list[str] = []
    techniques_unique_to_team: list[str] = []
    split_matches_consensus: Optional[bool] = None
    reviewer_audit: ReviewerAudit = ReviewerAudit()
    lessons: list[Lesson] = []
    recommended_changes_for_planner: list[ChangeRequest] = []
    notes: list[str] = []


class CancelRequest(BaseModel):
    action: str                    # action code of a rule-based change request the critic thinks does not fit
    reason: str


class Critique(BaseModel):
    """What the LLM critic returns. Advisory only: it can never approve, block, or see the holdout."""
    concerns: list[Finding] = []
    suggested_changes: list[ChangeRequest] = []
    cancel: list[CancelRequest] = []
    domain_notes: str = ""


class CritiqueRecord(BaseModel):
    """The critique after code-enforced guardrails, plus what was dropped and why (for audit)."""
    iteration: int
    status: Literal["ok", "skipped", "error"] = "ok"
    model: str = ""
    concerns: list[Finding] = []
    suggested_changes: list[ChangeRequest] = []
    cancelled: list[CancelRequest] = []
    rejected: list[str] = []       # guardrail decisions: dropped actions, refused cancellations, capped severities
    domain_notes: str = ""
    error: str = ""
    prompt: str = ""
    raw_response: str = ""


class IterationRecord(BaseModel):
    iteration: int
    plan: Plan
    worker: Optional[WorkerOutput] = None
    review_pre: Optional[ReviewerOutput] = None
    critique: Optional[CritiqueRecord] = None
    benchmark: Optional[BenchmarkReport] = None
    review_final: Optional[ReviewerOutput] = None
    plan_diff: list[str] = []


class RunState(BaseModel):
    request: UserRequest
    run_dir: str
    data_path: str = ""
    profile: dict[str, Any] = {}
    plan: Optional[Plan] = None
    iteration: int = 0
    history: list[IterationRecord] = []
    best_iteration: Optional[int] = None
    final_verdict: Optional[Verdict] = None
    stop_reason: str = ""
