"""Build one notebook per iteration, structured like the project template (tmp/AIML_Project_1_Filled.ipynb):
Problem Statement -> Libraries -> Data Overview -> EDA (uni/bi/multivariate) -> Split + missing values ->
Model Building -> Hyperparameter Tuning -> Final Model Selection -> Insights and Recommendations.
Every code cell is executed while the notebook is built, and every "Observations" block is written from the
numbers that cell actually produced."""
from __future__ import annotations
import json, re, textwrap
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

from nbexec import Notebook
from schemas import IterationRecord, RunState

CLF_MODELS = {
    "logistic_regression": "LogisticRegression(max_iter=2000, class_weight=CW, random_state=SEED{p})",
    "decision_tree": "DecisionTreeClassifier(class_weight=CW, random_state=SEED{p})",
    "random_forest": "RandomForestClassifier(class_weight=CW, random_state=SEED, n_jobs=-1{p})",
    "gradient_boosting": "HistGradientBoostingClassifier(class_weight=CW, random_state=SEED{p})",
    "neural_network": "MLPClassifier(max_iter=400, early_stopping=True, random_state=SEED{p})",
    "voting_ensemble": "VotingClassifier([('lr', LogisticRegression(max_iter=2000, class_weight=CW)), ('rf', RandomForestClassifier(200, class_weight=CW, random_state=SEED, n_jobs=-1)), ('hgb', HistGradientBoostingClassifier(class_weight=CW, random_state=SEED))], voting='soft')",
}
REG_MODELS = {
    "linear_regression": "LinearRegression()", "ridge": "Ridge(random_state=SEED{p})", "lasso": "Lasso(max_iter=5000, random_state=SEED{p})",
    "decision_tree": "DecisionTreeRegressor(random_state=SEED{p})", "random_forest": "RandomForestRegressor(random_state=SEED, n_jobs=-1{p})",
    "gradient_boosting": "HistGradientBoostingRegressor(random_state=SEED{p})", "neural_network": "MLPRegressor(max_iter=400, early_stopping=True, random_state=SEED{p})",
    "voting_ensemble": "VotingRegressor([('ridge', Ridge()), ('rf', RandomForestRegressor(200, random_state=SEED, n_jobs=-1)), ('hgb', HistGradientBoostingRegressor(random_state=SEED))])",
}
PRETTY = {"logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree", "random_forest": "Random Forest", "gradient_boosting": "Gradient Boosting",
          "neural_network": "Neural Network (MLP)", "voting_ensemble": "Voting Ensemble", "linear_regression": "Linear Regression", "ridge": "Ridge", "lasso": "Lasso", "baseline": "Baseline"}
SHORT = {"logistic_regression": "logreg", "decision_tree": "dtree", "random_forest": "rf", "gradient_boosting": "gb", "neural_network": "mlp",
         "voting_ensemble": "vote", "linear_regression": "linreg", "ridge": "ridge", "lasso": "lasso", "baseline": "baseline"}
METRIC_COL = {"f1": "F1", "f1_macro": "F1", "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "roc_auc": "ROC-AUC", "r2": "R2", "rmse": "RMSE", "mae": "MAE"}
T = lambda s: textwrap.dedent(s).strip("\n")


def obs(*bullets):
    return "**Observations:**\n\n" + "\n".join(f"- {b}" for b in bullets if b)


def pct(x, d=1): return f"{100 * x:.{d}f}%"
def num(x, d=3): return f"{x:.{d}g}" if abs(x) < 1e5 else f"{x:,.0f}"


def split_code(plan):
    st, tgt, g, t = plan.split_strategy.type, plan.target, plan.group_column, plan.time_column
    hf, seed = plan.holdout_fraction, plan.seed
    vf = plan.split_strategy.parameters.get("val_fraction", 0.2) / (1 - hf)
    strat = "stratified" in st
    if st == "time":
        return T(f"""
        # TIME split: sort by '{t}'. Oldest rows train, the next block validates, the newest rows form the holdout.
        order = np.argsort(pd.to_datetime(data['{t}']).values, kind='stable')
        n_hold = int(round(len(data) * {hf}))
        dev, holdout = data.iloc[order[:-n_hold]].reset_index(drop=True), data.iloc[order[-n_hold:]].reset_index(drop=True)
        n_val = int(round(len(dev) * {vf}))
        data_train, data_val = dev.iloc[:-n_val], dev.iloc[-n_val:]""")
    if st == "group":
        return T(f"""
        # GROUP split: every '{g}' stays entirely in one partition (no entity leakage).
        idx = np.arange(len(data))
        dev_i, hold_i = next(GroupShuffleSplit(1, test_size={hf}, random_state=SEED).split(idx, groups=data['{g}']))
        dev, holdout = data.iloc[dev_i].reset_index(drop=True), data.iloc[hold_i].reset_index(drop=True)
        tr_i, va_i = next(GroupShuffleSplit(1, test_size={vf!r}, random_state=SEED).split(dev, groups=dev['{g}']))
        data_train, data_val = dev.iloc[tr_i], dev.iloc[va_i]""")
    s_ = f"stratify=data['{tgt}']" if strat else "stratify=None"
    head = f"""
        # {st.upper()} split. The holdout is carved out FIRST.
        idx = np.arange(len(data))
        dev_i, hold_i = train_test_split(idx, test_size={hf}, random_state=SEED, {s_})
        dev, holdout = data.iloc[np.sort(dev_i)].reset_index(drop=True), data.iloc[np.sort(hold_i)].reset_index(drop=True)"""
    if st in ("kfold", "stratified_kfold"):
        kf = f"StratifiedKFold(5, shuffle=True, random_state=SEED).split(dev, dev['{tgt}'])" if strat else "KFold(5, shuffle=True, random_state=SEED).split(dev)"
        return T(head) + "\n" + T(f"""
        tr_i, va_i = next(iter({kf}))   # validation = first fold of 5
        data_train, data_val = dev.iloc[tr_i], dev.iloc[va_i]""")
    s2 = f"stratify=dev['{tgt}']" if strat else "stratify=None"
    return T(head) + "\n" + T(f"""
        tr_i, va_i = train_test_split(np.arange(len(dev)), test_size={vf!r}, random_state=SEED, {s2})
        data_train, data_val = dev.iloc[np.sort(tr_i)], dev.iloc[np.sort(va_i)]""")


def cv_code(plan, folds):
    st, g = plan.split_strategy.type, plan.group_column
    if st == "time": return f"cv = TimeSeriesSplit({folds}); groups = None"
    if st == "group": return f"cv = GroupKFold({folds}); groups = data_train['{g}'].values"
    if "stratified" in st: return f"cv = StratifiedKFold({folds}, shuffle=True, random_state=SEED); groups = None"
    return f"cv = KFold({folds}, shuffle=True, random_state=SEED); groups = None"


def build(state: RunState, rec: IterationRecord, prev: IterationRecord | None, run_dir: Path, cfg: dict, out_path: Path) -> list[str]:
    req, plan, w, prof = state.request, rec.plan, rec.worker, state.profile
    fin, pre, bm = rec.review_final, rec.review_pre, rec.benchmark
    it, n_it = rec.iteration, len(state.history)
    clf = plan.problem_type.value.endswith("classification"); binary = plan.problem_type.value == "binary_classification"
    if plan.problem_type.value == "clustering":
        raise NotImplementedError("Iteration notebooks for clustering runs are not implemented yet.")
    pm, hib, tgt = plan.primary_metric, plan.higher_is_better, plan.target
    mc = METRIC_COL.get(pm, pm.upper())
    thr = req.threshold
    results = {r.name: r for r in w.results}
    models_clf = CLF_MODELS if clf else REG_MODELS
    mnames = [m.name for m in plan.models if m.name in results and results[m.name].error is None]
    used = [a for a in plan.feature_plan if a.action == "use"]
    dt = [a.column for a in used if a.datetime_decompose]
    oh = [a.column for a in used if a.encoding == "onehot"]
    od = [a.column for a in used if a.encoding in ("ordinal", "target")]
    numa = [a for a in used if not a.datetime_decompose and a.encoding not in ("onehot", "ordinal", "target")]
    lg = sorted(a.column for a in numa if a.transform == "log1p")   # alphabetical, exactly as tools/features.py orders them
    sc = [a.column for a in numa if a.transform != "log1p" and a.scaling != "none"] + [f"{c}__{p}" for c in dt for p in ("year", "month", "dow", "day")]
    ns_ = [a.column for a in numa if a.transform != "log1p" and a.scaling == "none"]
    feats = [a.column for a in used]
    src = req.kaggle_dataset or req.benchmark_slug or Path(state.data_path).name
    data_path = str(Path(state.data_path).resolve())
    nb = Notebook(); ns = nb.ns
    facts: list[str] = []          # short data-grounded findings reused in the insights section

    # ------------------------------------------------------------------ Problem statement
    raw = pd.read_parquet(data_path) if data_path.endswith((".parquet", ".pq")) else pd.read_csv(data_path)
    nb.md("# **Problem Statement**")
    nb.md("## **Business Context**")
    if req.business_context:
        nb.md(req.business_context)
    else:
        nb.md(f"*No business background was supplied for this run (pass `--business-context` to add it), so this section is generated from the request.*\n\n"
              f"The business question is: **{req.user_goal}**\n\nThe analysis uses `{src}` ({len(raw):,} rows x {raw.shape[1]} columns). "
              f"Success is judged by `{pm}` {'at least' if hib else 'at most'} **{thr}** on data the model never saw." if thr is not None else
              f"*No business background was supplied for this run (pass `--business-context` to add it).*\n\nThe business question is: **{req.user_goal}**. The analysis uses `{src}` ({len(raw):,} rows x {raw.shape[1]} columns).")
    nb.md("## **Objective**")
    if clf:
        cb = prof.get("class_balance", {}); cls_txt = ", ".join(f"`{k}` ({v:.0%})" for k, v in cb.items())
        why = (f" Because the classes are imbalanced, plain accuracy would be misleading, so the model is judged on `{pm}`." if prof.get("minority_fraction", 1) < 0.3 else f" It is judged on `{pm}`.")
        obj = f"Build a **{'binary' if binary else 'multiclass'} classifier** that predicts `{tgt}` for every record (classes: {cls_txt}).{why}"
    else:
        obj = f"Build a **regression model** that predicts the numeric value of `{tgt}`. It is judged on `{pm}`."
    nb.md(obj + f"\n\nThis notebook documents **iteration {it} of {n_it}** of the four-agent loop (Planner -> Worker -> Reviewer -> Benchmarker). Causal claims are out of scope: the model finds patterns that predict `{tgt}`, not what causes it.")
    nb.md("## **Data Dictionary**")
    dd = req.data_dictionary
    if dd and Path(dd).exists(): dd = Path(dd).read_text()
    if dd:
        nb.md(dd)
    else:
        rows = ["| Column | Data Type | Role | Missing % | Distinct values |", "| --- | --- | --- | --- | --- |"]
        act = {a.column: a for a in plan.feature_plan}
        for c, info in prof["columns"].items():
            role = "**target**" if c == tgt else ("dropped: " + act[c].reason if c in act and act[c].action == "drop" else "predictor")
            rows.append(f"| {c} | {info['dtype']} | {role} | {100 * info['missing_frac']:.1f} | {info['n_unique']} |")
        nb.md("*Auto-generated from the data (no data dictionary was supplied; pass `--data-dictionary` to add column descriptions).*\n\n" + "\n".join(rows))

    # ------------------------------------------------------------------ This iteration
    nb.md("# **About This Iteration**")
    lines = [f"- **Iteration:** {it} of {n_it} in this run (final run outcome: {state.final_verdict.value if state.final_verdict else 'in progress'}, {state.stop_reason or 'loop still running'})",
             f"- **Reviewer verdict for this iteration:** {fin.verdict.value}; best model `{fin.best_model}`, validation {pm} = {fin.validation_metric:.4f}"]
    if it == 1:
        lines.append("- **Plan:** initial plan from the Planner (see rationale below).")
    else:
        lines.append("- **What changed since the previous iteration** (Planner responses to Reviewer requests):")
        lines += [f"    - {c}" for c in plan.changes_from_previous_plan] or ["    - nothing"]
        if prev:
            lines.append(f"- **Validation {pm}:** {prev.review_final.validation_metric:.4f} (iteration {it - 1}) -> {fin.validation_metric:.4f} (this iteration)")
    lines += [f"- **Planner rationale:** {plan.rationale}", f"- **Split:** `{plan.split_strategy.type}`. {plan.split_strategy.justification}",
              f"- **Models in plan:** {[PRETTY.get(m.name, m.name) for m in plan.models]}; class weights {'on' if plan.class_weight_balanced else 'off'}; search draws per model {plan.search_iterations}",
              f"- **Seed:** {plan.seed}. Agent artifacts for this iteration are in `iter_{it}/planner|worker|reviewer|benchmarker/`."]
    nb.md("\n".join(lines))

    # ------------------------------------------------------------------ Libraries / data
    nb.md("# **Installing and Importing the Necessary Libraries**")
    nb.code("# !pip install pandas numpy scikit-learn scipy matplotlib seaborn", run=False)
    nb.code(T("""
        import time, warnings
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import seaborn as sns
        from scipy import stats

        from sklearn.model_selection import (train_test_split, GroupShuffleSplit, StratifiedKFold, KFold, GroupKFold,
                                             TimeSeriesSplit, RandomizedSearchCV)
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, FunctionTransformer
        from sklearn.dummy import DummyClassifier, DummyRegressor
        from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
        from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier,
                                      HistGradientBoostingRegressor, VotingClassifier, VotingRegressor)
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        from sklearn.metrics import (accuracy_score, recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix,
                                     r2_score, mean_squared_error, mean_absolute_error, make_scorer)
        from sklearn.inspection import permutation_importance

        from threadpoolctl import threadpool_limits
        threadpool_limits(1)   # small tabular data: one thread is faster and makes runs bit-for-bit repeatable

        warnings.filterwarnings('ignore')
        sns.set_style('whitegrid')
        pd.set_option('display.max_columns', None)
        try:
            from IPython.display import display
        except ImportError:
            display = print
        """))
    nb.md("# **Loading the Data**")
    nb.code(f"data = pd.read_{'parquet' if data_path.endswith(('.parquet', '.pq')) else 'csv'}({data_path!r})   # edit this path if you move the notebook")

    # ------------------------------------------------------------------ Data overview
    nb.md("# **Data Overview**\n\n## Viewing the first and last 5 rows of the dataset")
    nb.md("Examine the first and last five rows of the dataset. Identify the available features, observe the values stored in each column, and become familiar with the dataset's structure.")
    nb.code("display(data.head())\ndisplay(data.tail())")
    d = ns["data"]
    nb.md(obs(f"The dataset has {d.shape[1]} columns; the target is `{tgt}`.",
              f"Numeric columns: {len(d.select_dtypes('number').columns)}; non-numeric columns: {[c for c in d.columns if c not in d.select_dtypes('number').columns][:8]}."))
    nb.md("## Checking the shape of the dataset")
    nb.code("print(f'Number of rows: {data.shape[0]:,}')\nprint(f'Number of columns: {data.shape[1]}')")
    nb.md(obs(f"The dataset has {len(d):,} rows and {d.shape[1]} columns" + ("; with only a few hundred rows, validation scores are noisy and a small holdout can disagree with them." if len(d) < 1500 else ".")))
    nb.md("## Checking the attribute types")
    nb.code("data.info()")
    nb.md(obs(f"{len(d.select_dtypes('number').columns)} numeric and {d.shape[1] - len(d.select_dtypes('number').columns)} non-numeric columns.",
              f"Columns the Planner dropped from modelling: {[a.column + ' (' + a.reason + ')' for a in plan.feature_plan if a.action == 'drop'] or 'none'}."))
    nb.md("## Checking the statistical summary")
    nb.code("data.describe().T")
    ds_ = d.describe().T; rng_ = (ds_["max"] - ds_["min"]).sort_values(ascending=False)
    nb.md(obs(f"Widest-ranging column: `{rng_.index[0]}` ({num(ds_.loc[rng_.index[0], 'min'])} to {num(ds_.loc[rng_.index[0], 'max'])}); narrowest: `{rng_.index[-1]}` ({num(ds_.loc[rng_.index[-1], 'min'])} to {num(ds_.loc[rng_.index[-1], 'max'])}).",
              "Columns sit on very different scales, so scaling is applied inside the model pipeline." if rng_.iloc[0] > 50 * max(rng_.iloc[-1], 1e-9) else None,
              "Negative values appear in: " + ", ".join(f"`{c}`" for c in ds_.index[ds_['min'] < 0][:5]) + "." if (ds_['min'] < 0).any() else None))
    nb.md("## Checking for missing values")
    nb.code(T("""
        missing = pd.DataFrame({'missing_count': data.isnull().sum(), 'missing_%': (data.isnull().mean() * 100).round(2)})
        missing[missing['missing_count'] > 0].sort_values('missing_%', ascending=False)"""))
    ms = ns["missing"]; ms = ms[ms["missing_count"] > 0].sort_values("missing_%", ascending=False)
    nb.md(obs("No missing values." if ms.empty else f"{len(ms)} column(s) have missing values: " + ", ".join(f"`{i}` ({r['missing_%']:.1f}%)" for i, r in ms.head(6).iterrows()) + ".",
              None if ms.empty else ("Columns above 60% missing are dropped by the Planner; the rest are imputed with training-set statistics (see the Missing Value Treatment section)." )))
    nb.md("## Checking for duplicate values")
    nb.code("print(f'Number of duplicate rows: {data.duplicated().sum()}')")
    nb.md(obs(f"{int(d.duplicated().sum())} duplicate rows" + (" (kept: they may be genuine repeated records)." if d.duplicated().sum() else ", so no records need to be removed.")))

    # ------------------------------------------------------------------ Preprocessing basics + split
    nb.md("# **Data Preprocessing**")
    prep_lines = [f"- Rows whose target `{tgt}` is missing are removed (the model cannot learn from them)."]
    if plan.time_column: prep_lines.append(f"- Rows whose `{plan.time_column}` cannot be parsed as a date are removed so they can be ordered in time.")
    nb.md("\n".join(prep_lines))
    nb.code(f"SEED = {plan.seed}\nCW = {repr('balanced') if plan.class_weight_balanced else 'None'}   # class weights {'on' if plan.class_weight_balanced else 'off'}\nTARGET = {tgt!r}\n\n"
            f"n_before = len(data)\ndata = data[data[TARGET].notna()].reset_index(drop=True)\n" +
            (f"data = data[pd.to_datetime(data['{plan.time_column}'], errors='coerce').notna()].reset_index(drop=True)\n" if plan.time_column else "") +
            "print(f'Rows removed: {n_before - len(data)} of {n_before}')")
    nb.md(obs(f"{ns['n_before'] - len(ns['data'])} row(s) removed; {len(ns['data']):,} remain."))

    if plan.engineered_features:
        import inspect
        from tools.features import apply_engineering
        nb.md("## Feature engineering (Planner decision)\n\nUntuned default models scored as well as the tuned ones, so searching harder was not helping. The Planner therefore derived new columns from what the data shows. "
              "Each rule works on one row at a time and learns nothing from the data, so it is safe to apply before splitting and cannot leak the holdout or validation rows.\n\n"
              + "\n".join(f"- **`{e.name}`** ({e.kind.replace('_', ' ')} of {', '.join('`' + c + '`' for c in e.sources)}): {e.reason}." for e in plan.engineered_features))
        nb.code("import re\n\n" + inspect.getsource(apply_engineering) + f"\nENGINEERED = {[e.model_dump(include={'name', 'kind', 'sources'}) for e in plan.engineered_features]!r}\n"
                "data = apply_engineering(data, ENGINEERED)\nprint('New columns:', [e['name'] for e in ENGINEERED])\ndata[[e['name'] for e in ENGINEERED]].head()")
        newc = ns["data"][[e.name for e in plan.engineered_features]]
        nb.md(obs(*[f"`{e.name}`: " + (f"{int(newc[e.name].sum()):,} rows flagged ({newc[e.name].mean():.0%})" if e.kind == "missing_flag" else
                    f"mean {newc[e.name].mean():.2f}, max {newc[e.name].max():.0f}" if e.kind == "count_total" else
                    f"{newc[e.name].nunique()} levels, most common " + ", ".join(f"`{k}` ({v:,})" for k, v in newc[e.name].value_counts().head(3).items())) + "." for e in plan.engineered_features]))

    nb.md("## Splitting the data into train, validation, and holdout sets")
    nb.md(f"**Strategy: `{plan.split_strategy.type}`.** {plan.split_strategy.justification}\n\nThe **holdout ({plan.holdout_fraction:.0%}) is carved out first and its labels are never used in this notebook**: only the Reviewer agent evaluates it, once per iteration. "
          "All exploration below uses the **training rows only**, so nothing learned from the validation or holdout rows can leak into modelling decisions.")
    nb.code(split_code(plan))
    nb.code(T(f"""
        FEATURES = {feats!r}
        DATETIME = {dt!r}

        def add_datetime_parts(X):
            \"\"\"Stateless date decomposition; safe to apply before fitting anything.\"\"\"
            X = X.copy()
            for c in DATETIME:
                d_ = pd.to_datetime(X[c], errors='coerce')
                X[c + '__year'], X[c + '__month'], X[c + '__dow'], X[c + '__day'] = d_.dt.year, d_.dt.month, d_.dt.dayofweek, d_.dt.day
                X = X.drop(columns=[c])
            return X

        X_train, y_train = add_datetime_parts(data_train[FEATURES]), data_train[TARGET]
        X_valid, y_valid = add_datetime_parts(data_val[FEATURES]), data_val[TARGET]
        n_holdout = len(holdout); del holdout        # holdout rows are not used anywhere in this notebook
        print(f'Train: {{len(X_train):,}} | Validation: {{len(X_valid):,}} | Holdout (reserved): {{n_holdout:,}}')"""))
    if clf:
        nb.code(T("""
            POS = sorted(y_train.unique())[-1]     # positive class for binary metrics
            for name, y_ in [('Train', y_train), ('Validation', y_valid)]:
                print(f'{name:<11s}' + '  '.join(f'{k}: {v:.1%}' for k, v in y_.value_counts(normalize=True).sort_index().items()))"""))
        yt, yv = ns["y_train"], ns["y_valid"]
        nb.md(obs(f"Train / validation / holdout sizes: {len(yt):,} / {len(yv):,} / {ns['n_holdout']:,} rows.",
                  "Class shares in train and validation: " + "; ".join(f"`{k}` {pct(v)} vs {pct(yv.value_counts(normalize=True).get(k, 0))}" for k, v in yt.value_counts(normalize=True).sort_index().items()) + ".",
                  ("The split is chronological, so the later validation period can differ from training; a score gap between them is expected." if plan.split_strategy.type == "time" else
                   "Class shares are similar across the splits, so the stratified split worked." if "stratified" in plan.split_strategy.type else None)))
    else:
        nb.code("print(pd.DataFrame({'train': y_train.describe(), 'validation': y_valid.describe()}).round(3))")
        nb.md(obs(f"Train / validation / holdout sizes: {len(ns['y_train']):,} / {len(ns['y_valid']):,} / {ns['n_holdout']:,} rows.",
                  f"Target mean: train {num(ns['y_train'].mean())}, validation {num(ns['y_valid'].mean())}."))

    # ------------------------------------------------------------------ EDA
    nb.md("# **Exploratory Data Analysis**\n\nAll plots use the **training rows** (`data_train`).\n\n## Utility Functions")
    nb.code(T("""
        def histogram(data_df, col, title='Histogram', xlabel=None, ylabel='Frequency'):
            plt.figure(figsize=(9, 3.6))
            sns.histplot(data_df[col], bins=40, kde=True)
            plt.title(title); plt.xlabel(xlabel if xlabel else col); plt.ylabel(ylabel)
            plt.tight_layout(); plt.show()

        def barchart(data_df, x_col, y_col=None, title='Bar Chart', xlabel=None, ylabel=None, rot_degrees=30):
            plt.figure(figsize=(8, 4.5))
            if y_col:   # bivariate: mean of y per level of x
                sns.barplot(x=x_col, y=y_col, data=data_df)
            else:       # univariate count plot
                sns.countplot(data=data_df, x=x_col, order=data_df[x_col].value_counts().index)
            plt.title(title); plt.xlabel(xlabel if xlabel else x_col); plt.ylabel(ylabel if ylabel else ('Count' if not y_col else y_col))
            plt.xticks(rotation=rot_degrees, ha='right'); plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.tight_layout(); plt.show()

        def boxplot(data_df, x_col, y_col, title='Box Plot', xlabel=None, ylabel=None):
            plt.figure(figsize=(6, 3.8))
            sns.boxplot(data=data_df, x=x_col, y=y_col)
            plt.title(title); plt.xlabel(xlabel if xlabel else x_col); plt.ylabel(ylabel if ylabel else y_col)
            plt.tight_layout(); plt.show()

        def scatterplot(data_df, x_col, y_col, title='Scatter Plot', xlabel=None, ylabel=None):
            plt.figure(figsize=(6, 3.8))
            sns.scatterplot(data=data_df, x=x_col, y=y_col, alpha=0.5)
            plt.title(title); plt.xlabel(xlabel if xlabel else x_col); plt.ylabel(ylabel if ylabel else y_col)
            plt.tight_layout(); plt.show()"""))
    trn = ns["data_train"]
    NUM = [c for c in feats if c in trn and c not in dt and pd.api.types.is_numeric_dtype(trn[c]) and trn[c].nunique() > 10]
    CAT = [c for c in feats if c in trn and c not in dt and c not in NUM and trn[c].nunique() <= 30]
    HIGH = [c for c in feats if c in trn and c not in dt and c not in NUM and trn[c].nunique() > 30]
    nb.code(f"NUM = {NUM!r}   # continuous-ish numeric predictors\nCAT = {CAT!r}   # categorical predictors (plus numeric columns with <= 10 distinct values)\n"
            + (f"# Skipped in association tests: {HIGH!r} (more than 30 levels; behave like identifiers)\n" if HIGH else "") +
            "eda = data_train.copy()\n" + (f"eda['y_pos'] = (eda[TARGET] == POS).astype(int)   # 1 when the row belongs to the positive class '{{POS}}'\n" if binary else "") + "eda.shape")

    # ranking
    if clf:
        rank_code = T("""
            def cramers_v(x, y):
                ct = pd.crosstab(x, y); chi2, p, _, _ = stats.chi2_contingency(ct)
                return np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))), p

            rows = []
            for c in NUM:
                d_ = eda[[c, TARGET]].dropna(); groups = [g[c].values for _, g in d_.groupby(TARGET)]
                p = stats.mannwhitneyu(*groups).pvalue if len(groups) == 2 else stats.kruskal(*groups).pvalue
                s = abs(roc_auc_score(d_[TARGET] == POS, d_[c]) - 0.5) * 2 if len(groups) == 2 else np.nan
                rows.append((c, 'numeric', s, p))
            for c in CAT:
                d_ = eda[[c, TARGET]].dropna()
                if d_[c].nunique() > 1:
                    v, p = cramers_v(d_[c], d_[TARGET]); rows.append((c, 'categorical', v, p))
            A = pd.DataFrame(rows, columns=['feature', 'kind', 'strength', 'p_value']).sort_values('strength', ascending=False).reset_index(drop=True)
            A['significant (p<0.05)'] = A['p_value'] < 0.05
            A.round(4)""")
    else:
        rank_code = T("""
            rows = []
            for c in NUM:
                d_ = eda[[c, TARGET]].dropna(); rho, p = stats.spearmanr(d_[c], d_[TARGET]); rows.append((c, 'numeric', abs(rho), p))
            for c in CAT:
                d_ = eda[[c, TARGET]].dropna()
                if d_[c].nunique() > 1:
                    gs = [g[TARGET].values for _, g in d_.groupby(c)]; H, p = stats.kruskal(*gs)
                    rows.append((c, 'categorical', max(0.0, (H - len(gs) + 1) / (len(d_) - len(gs))), p))
            A = pd.DataFrame(rows, columns=['feature', 'kind', 'strength', 'p_value']).sort_values('strength', ascending=False).reset_index(drop=True)
            A['significant (p<0.05)'] = A['p_value'] < 0.05
            A.round(4)""")
    nb.md("## Ranking the features by association with the target\n\nBefore plotting, rank every predictor by how strongly it relates to the target "
          + ("(numeric: single-feature separation = |AUC - 0.5| x 2; categorical: Cramer's V; both 0 = no signal, 1 = perfect). " if clf else "(numeric: |Spearman rho|; categorical: eta-squared). ")
          + "The strongest features are plotted first.")
    nb.code(rank_code)
    A = ns["A"]
    top = A.head(5)
    nb.md(obs("Strongest relationships with the target: " + ", ".join(f"`{r.feature}` ({r.strength:.2f})" for r in top.itertuples()) + ".",
              ("No statistically significant relationship (p < 0.05) for: " + ", ".join(f"`{f}`" for f in A[~A['significant (p<0.05)']].feature) + ".") if (~A['significant (p<0.05)']).any() else "Every predictor has a statistically significant relationship with the target.",
              "Association is not causation, and strength values for numeric and categorical features are only roughly comparable."))
    facts += [f"`{r.feature}` ({r.kind}, strength {r.strength:.2f})" for r in top.head(3).itertuples()]
    ranked_num = [f for f in A.feature if f in NUM]; ranked_cat = [f for f in A.feature if f in CAT]

    # univariate
    nb.md("## Univariate Analysis")
    nb.md(f"### `{tgt}`")
    if clf:
        nb.code(f"barchart(eda, TARGET, title='Target Distribution: {tgt}', xlabel=TARGET, rot_degrees=0)\neda[TARGET].value_counts().to_frame('count').assign(percent=lambda t: (t['count'] / t['count'].sum() * 100).round(1))")
        vc = ns["eda"][tgt].value_counts()
        imb = vc.max() / vc.min()
        nb.md(obs(f"Class shares in training: " + "; ".join(f"`{k}` {pct(v / vc.sum())} ({v:,})" for k, v in vc.items()) + f" (imbalance ratio {imb:.1f} : 1).",
                  f"Predicting the majority class every time would score {pct(vc.max() / vc.sum())} accuracy while finding none of the minority class, so accuracy alone is misleading; {mc} is used instead." if imb > 3 else
                  f"The classes are reasonably balanced, so accuracy is a meaningful headline number."))
    else:
        nb.code("histogram(eda, TARGET, title='Target Distribution')\neda[TARGET].describe().to_frame().T.assign(skew=eda[TARGET].skew())")
        t_ = ns["eda"][tgt]
        nb.md(obs(f"`{tgt}` ranges from {num(t_.min())} to {num(t_.max())} (median {num(t_.median())}, mean {num(t_.mean())}), skew {t_.skew():.2f}.",
                  "A strong right skew suggests a log transform of the target may help linear models." if t_.skew() > 1 else None))
    for c in ranked_num[:12]:
        nb.md(f"### `{c}`")
        nb.code(f"histogram(eda, {c!r}, title='Distribution of {c}')")
        s = ns["eda"][c].dropna(); q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
        out = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).mean(); sk = s.skew()
        nb.md(obs(f"Ranges from {num(s.min())} to {num(s.max())}; median {num(s.median())}, mean {num(s.mean())}; skew {sk:.2f} ({'strongly right-skewed' if sk > 1 else 'right-skewed' if sk > 0.5 else 'strongly left-skewed' if sk < -1 else 'left-skewed' if sk < -0.5 else 'roughly symmetric'}).",
                  f"{pct(out)} of values lie outside the 1.5 x IQR fences" + (" (heavy tails; a log transform is applied in the pipeline)." if c in lg else "."),
                  f"{pct(ns['eda'][c].isna().mean())} of the values are missing." if ns['eda'][c].isna().any() else None))
    if len(ranked_num) > 12: nb.md(f"*{len(ranked_num) - 12} further numeric predictors are summarised in the statistical-summary table above.*")
    for c in ranked_cat[:8]:
        nb.md(f"### `{c}`")
        nb.code(f"barchart(eda, {c!r}, title='Counts of {c}', rot_degrees=0)")
        vcc = ns["eda"][c].value_counts(normalize=True)
        nb.md(obs(f"{ns['eda'][c].nunique()} levels; the most common is `{vcc.index[0]}` ({pct(vcc.iloc[0])}).",
                  f"Levels under 5% of rows: {[str(i) for i in vcc[vcc < 0.05].index[:6]]}; these are grouped as infrequent by the one-hot encoder." if (vcc < 0.05).any() and c in oh else None))

    # bivariate
    nb.md("## Bivariate Analysis")
    for c in ranked_cat[:6]:
        nb.md(f"### `{c}` vs `{tgt}`")
        if binary:
            nb.code(f"barchart(data_df=eda, x_col={c!r}, y_col='y_pos', title='Share of rows in class {{POS}} by {c}', xlabel={c!r}, ylabel='Share in class ' + str(POS), rot_degrees=0)\n"
                    f"eda.groupby({c!r})['y_pos'].agg(rows='size', rate='mean').round(3)")
            g = ns["eda"].groupby(c)["y_pos"].agg(rows="size", rate="mean"); g = g[g.rows >= 10]
            r = A[A.feature == c].iloc[0]
            if len(g) >= 2:
                nb.md(obs(f"The share of class `{ns['POS']}` is highest for `{g.rate.idxmax()}` ({pct(g.rate.max())}, n={g.rows[g.rate.idxmax()]}) and lowest for `{g.rate.idxmin()}` ({pct(g.rate.min())}, n={g.rows[g.rate.idxmin()]}).",
                          f"Association strength {r.strength:.2f} (p = {r.p_value:.2g}): {'statistically significant' if r.p_value < 0.05 else 'not statistically significant'}."))
                facts.append(f"`{c}`: class {ns['POS']} share {pct(g.rate.max())} for `{g.rate.idxmax()}` vs {pct(g.rate.min())} for `{g.rate.idxmin()}`")
        elif clf:
            nb.code(f"pd.crosstab(eda[{c!r}], eda[TARGET], normalize='index').round(3)")
            nb.md(obs(f"Class mix differs across `{c}` levels (strength {A[A.feature == c].iloc[0].strength:.2f})."))
        else:
            nb.code(f"boxplot(eda, {c!r}, TARGET, title='{tgt} by {c}')")
            nb.md(obs(f"Association strength {A[A.feature == c].iloc[0].strength:.2f} (eta-squared)."))
    for c in ranked_num[:6]:
        nb.md(f"### `{c}` vs `{tgt}`")
        if clf:
            nb.code(f"boxplot(eda, TARGET, {c!r}, title='{c} by {tgt}')\neda.groupby(TARGET)[{c!r}].agg(['mean', 'median', 'std']).round(3)")
            g = ns["eda"].groupby(tgt)[c].median(); r = A[A.feature == c].iloc[0]
            nb.md(obs("Median `" + c + "` by class: " + ", ".join(f"`{k}` = {num(v)}" for k, v in g.items()) + ".",
                      f"Single-feature separation {r.strength:.2f} (p = {r.p_value:.2g}): " + ("the classes differ clearly." if r.strength > 0.3 else "a modest difference." if r.strength > 0.1 and r.p_value < 0.05 else "little to no difference.")))
            if r.strength > 0.2: facts.append(f"median `{c}`: " + " vs ".join(f"{num(v)} (`{k}`)" for k, v in g.items()))
        else:
            nb.code(f"scatterplot(eda, {c!r}, TARGET, title='{tgt} vs {c}')")
            rho = ns["eda"][[c, tgt]].corr(method="spearman").iloc[0, 1]
            nb.md(obs(f"Spearman rho = {rho:.2f}: " + ("a strong monotonic relationship." if abs(rho) > 0.6 else "a moderate relationship." if abs(rho) > 0.3 else "a weak relationship.")))
            if abs(rho) > 0.3: facts.append(f"`{c}` vs target: Spearman {rho:.2f}")

    nb.md("## Multivariate Analysis\n\n### Correlation Analysis")
    nb.md("Generate a correlation matrix for the numeric predictors. Examine the strength and direction of relationships between variables, identify highly correlated pairs, and look for multicollinearity that may affect model performance.")
    corr_cols = NUM[:20]
    if len(corr_cols) >= 2:
        nb.code(f"corr_cols = {corr_cols!r}\ncorr = eda[corr_cols].corr(method='spearman')\nplt.figure(figsize=(0.7 * len(corr_cols) + 4, 0.6 * len(corr_cols) + 3))\nsns.heatmap(corr, annot={len(corr_cols) <= 14}, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1)\nplt.title('Spearman correlation between numeric predictors'); plt.tight_layout(); plt.show()")
        cm = ns["corr"]; pairs = sorted(((a, b, cm.loc[a, b]) for i, a in enumerate(corr_cols) for b in corr_cols[i + 1:] if abs(cm.loc[a, b]) > 0.7), key=lambda t: -abs(t[2]))
        nb.md(obs("Highly correlated pairs (|rho| > 0.7): " + ", ".join(f"`{a}` & `{b}` ({r:.2f})" for a, b, r in pairs[:5]) + "." if pairs else "No pair of numeric predictors has |rho| > 0.7, so multicollinearity is not a concern.",
                  "Tree-based models tolerate correlated features, but linear models may become unstable; regularisation (ridge/lasso) helps." if pairs else None))
    else:
        nb.md(obs("Fewer than two continuous numeric predictors, so no correlation matrix is needed."))

    # ------------------------------------------------------------------ Missing value treatment
    nb.md("# **Missing Value Treatment**\n\n## Display the percentage of missing values")
    nb.code(T("""
        missing_pct = pd.DataFrame({'train_%': X_train.isnull().mean() * 100, 'validation_%': X_valid.isnull().mean() * 100}).round(2)
        missing_pct[(missing_pct > 0).any(axis=1)]"""))
    mp = ns["missing_pct"]; mp = mp[(mp > 0).any(axis=1)]
    miss_cols = list(mp.index)
    nb.md(obs("No predictor has missing values in any split." if mp.empty else "Missing values remain in: " + ", ".join(f"`{i}` (train {r['train_%']:.1f}%, validation {r['validation_%']:.1f}%)" for i, r in mp.iterrows()) + "."))
    if miss_cols:
        nb.md("Perform the following steps for every column with missing values:\n\n1. Choose the imputation strategy: **median** for numeric columns (robust to skew and outliers), **most frequent value** for categorical columns.\n"
              "2. Calculate the statistic using **only the training data**.\n3. Fill the missing values in the training and validation sets with that same training value, so nothing leaks from validation or holdout.")
        nb.code(f"MISSING_COLS = {miss_cols!r}\nfill_values = {{}}\nfor c in MISSING_COLS:\n    fill_values[c] = X_train[c].median() if pd.api.types.is_numeric_dtype(X_train[c]) else X_train[c].mode().iat[0]\n"
                "    X_train[c] = X_train[c].fillna(fill_values[c]); X_valid[c] = X_valid[c].fillna(fill_values[c])\n"
                "print('Training-set fill values:', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in fill_values.items()})\nprint('Missing values left:', int(X_train.isnull().sum().sum() + X_valid.isnull().sum().sum()))")
        nb.md(obs("Training-set fill values: " + ", ".join(f"`{k}` = {round(v, 3) if isinstance(v, float) else v}" for k, v in ns["fill_values"].items()) + ".",
                  f"{int(ns['X_train'].isnull().sum().sum() + ns['X_valid'].isnull().sum().sum())} missing values remain. The same rule also runs inside the model pipeline, so the holdout and any future data are treated identically."))
    else:
        nb.md("Nothing to impute. The model pipeline still contains imputers (fit on training data only) so future data with gaps is handled safely.")

    # ------------------------------------------------------------------ Model building
    nb.md("# **Model Building**")
    nb.md(f"All models are scikit-learn `Pipeline`s: a preprocessing step fit on the training data only (scaling, encoding, log transforms exactly as in the Planner's feature plan) followed by the estimator. "
          f"The baseline is a {'majority-class' if clf else 'mean'} predictor so improvement is measurable. Models to build in this iteration: **{', '.join(PRETTY.get(m, m) for m in mnames)}**.")
    parts = []
    if sc: parts.append(f"parts.append(('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler())]), {sc!r}))")
    if ns_: parts.append(f"parts.append(('num_raw', SimpleImputer(strategy='median'), {ns_!r}))")
    if lg: parts.append(f"parts.append(('num_log', Pipeline([('imp', SimpleImputer(strategy='median')), ('log', FunctionTransformer(lambda x: np.log1p(np.clip(x, 0, None)))), ('sc', StandardScaler())]), {lg!r}))")
    if oh: parts.append(f"parts.append(('onehot', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('oh', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=0.01, sparse_output=False))]), {oh!r}))")
    if od: parts.append(f"parts.append(('ordinal', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))]), {od!r}))")
    nb.md("## Preprocessing Pipeline")
    nb.code("parts = []\n" + "\n".join(parts) + "\n\ndef make_preprocessor():\n    return ColumnTransformer(parts, remainder='drop', verbose_feature_names_out=False)")
    nb.md("## Model Evaluation Criterion")
    nb.code(f"metric_of_choice = {mc!r}   # primary metric `{pm}`, {'higher' if hib else 'lower'} is better\nHIGHER_IS_BETTER = {hib}")
    why = plan.rationale.split(". ")[1] if ". " in plan.rationale else plan.rationale
    nb.md(f"The primary metric is **{mc}** ({'higher' if hib else 'lower'} is better)." + (f" Target: {mc} {'>=' if hib else '<='} {thr}." if thr is not None else " No numeric threshold was given: the model must clearly beat the baseline."))
    nb.md("## Utility Functions")
    if clf:
        nb.code(T(f"""
            BINARY = {binary}
            LABELS = sorted(y_train.unique())

            def model_performance(model, predictors, target):
                \"\"\"Accuracy, recall, precision, F1 (and ROC-AUC for binary problems).\"\"\"
                pred = model.predict(predictors)
                avg = 'binary' if BINARY else 'macro'
                kw = {{'pos_label': POS}} if BINARY else {{}}
                out = {{'Accuracy': accuracy_score(target, pred),
                        'Recall': recall_score(target, pred, average=avg, zero_division=0, **kw),
                        'Precision': precision_score(target, pred, average=avg, zero_division=0, **kw),
                        'F1': f1_score(target, pred, average=avg, zero_division=0, **kw)}}
                if BINARY and hasattr(model, 'predict_proba'):
                    out['ROC-AUC'] = roc_auc_score(target == POS, model.predict_proba(predictors)[:, list(model.classes_).index(POS)])
                return pd.DataFrame(out, index=[0])

            def plot_confusion_matrix(model, predictors, target):
                \"\"\"Confusion matrix with counts and percentages.\"\"\"
                cm = confusion_matrix(target, model.predict(predictors), labels=LABELS)
                labels = np.asarray([f'{{v:d}}\\n{{v / cm.sum():.1%}}' for v in cm.flatten()]).reshape(cm.shape)
                plt.figure(figsize=(5, 3.6)); sns.heatmap(cm, annot=labels, fmt='', cmap='Blues', xticklabels=LABELS, yticklabels=LABELS, cbar=False)
                plt.ylabel('True label'); plt.xlabel('Predicted label'); plt.tight_layout(); plt.show()"""))
        scoring_code = ("make_scorer(f1_score, pos_label=POS, zero_division=0)" if pm == "f1" else "make_scorer(precision_score, pos_label=POS, zero_division=0)" if pm == "precision" else
                        "make_scorer(recall_score, pos_label=POS, zero_division=0)" if pm == "recall" else repr({"accuracy": "accuracy", "roc_auc": "roc_auc", "f1_macro": "f1_macro"}.get(pm, "accuracy")))
    else:
        nb.code(T("""
            def model_performance(model, predictors, target):
                pred = model.predict(predictors)
                return pd.DataFrame({'R2': r2_score(target, pred), 'RMSE': mean_squared_error(target, pred) ** 0.5, 'MAE': mean_absolute_error(target, pred)}, index=[0])

            def plot_confusion_matrix(model, predictors, target):
                \"\"\"Regression equivalent: actual vs predicted.\"\"\"
                pred = model.predict(predictors)
                plt.figure(figsize=(4.8, 4)); plt.scatter(target, pred, s=8, alpha=0.4)
                lim = [min(target.min(), pred.min()), max(target.max(), pred.max())]; plt.plot(lim, lim, 'r--')
                plt.xlabel('Actual'); plt.ylabel('Predicted'); plt.tight_layout(); plt.show()"""))
        scoring_code = repr({"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}.get(pm, "r2"))
    nb.code(f"SCORING = {scoring_code}")

    def perf_cell(var, ctor_expr, label):
        nb.code(T(f"""
            {var} = Pipeline([('prep', make_preprocessor()), ('model', {ctor_expr})])
            {var}.fit(X_train, y_train)

            print('Training performance:')
            plot_confusion_matrix({var}, X_train, y_train)
            {var}_train_perf = model_performance({var}, X_train, y_train)
            display({var}_train_perf)

            print('Validation performance:')
            plot_confusion_matrix({var}, X_valid, y_valid)
            {var}_valid_perf = model_performance({var}, X_valid, y_valid)
            display({var}_valid_perf)"""))

    def better(a, b): return a > b if hib else a < b
    def gap_text(tr, va):
        g = (tr - va) if hib else (va - tr)
        return (f"a large train-to-validation gap ({tr:.3f} vs {va:.3f}), a clear sign of overfitting" if g > 0.15 else
                f"a moderate gap ({tr:.3f} vs {va:.3f}); some overfitting" if g > 0.05 else f"train and validation agree ({tr:.3f} vs {va:.3f}), so it generalises consistently")

    nb.md("## Baseline Model")
    nb.md(f"Train a {'majority-class' if clf else 'mean'} predictor. Any real model must beat it to be useful.")
    perf_cell("baseline", "DummyClassifier(strategy='most_frequent')" if clf else "DummyRegressor(strategy='mean')", "Baseline")
    bv = ns["baseline_valid_perf"][mc].iat[0]
    acc_b = ns['baseline_valid_perf']['Accuracy'].iat[0] if clf else None
    nb.md(obs(f"The baseline scores {mc} = {bv:.3f} on validation: this is the bar every real model must clear.",
              f"Its accuracy is {acc_b:.3f} even though it never predicts the minority class, which is why accuracy alone can mislead on imbalanced data." if clf and mc != 'Accuracy' and acc_b > 0.7 else None))
    for m in mnames:
        v = SHORT[m]
        nb.md(f"## {PRETTY[m]}")
        nb.md(f"Perform the following steps to train and evaluate the {PRETTY[m]} model with default hyperparameters{' and balanced class weights' if clf and plan.class_weight_balanced and m in ('logistic_regression', 'decision_tree', 'random_forest', 'gradient_boosting', 'voting_ensemble') else ''}:\n\n"
              "1. Create the pipeline and train it on the training data.\n2. Evaluate on the training set (confusion matrix and metrics).\n3. Evaluate on the validation set.\n4. Compare training and validation to assess overfitting or underfitting.")
        perf_cell(v, models_clf[m].format(p=""), PRETTY[m])
        tr, va = ns[f"{v}_train_perf"][mc].iat[0], ns[f"{v}_valid_perf"][mc].iat[0]
        nb.md(obs(f"{mc}: training {tr:.3f}, validation {va:.3f}: {gap_text(tr, va)}.",
                  f"It {'beats' if better(va, bv) else 'does not beat'} the baseline ({bv:.3f}) on validation."))
    names = ["baseline"] + mnames
    nb.md("## **Baseline Model Performance Comparison**\n\n### Training performance comparison")
    nb.code("models_train_comp_df = pd.concat([" + ", ".join(f"{SHORT[n]}_train_perf.T" for n in names) + "], axis=1)\nmodels_train_comp_df.columns = " + repr([PRETTY[n] for n in names]) + "\nprint('Training performance comparison:')\nmodels_train_comp_df")
    tc = ns["models_train_comp_df"].loc[mc]; vc0 = ns["models_valid_comp_df"] if "models_valid_comp_df" in ns else None
    nb.md(obs("Training scores show fit, not quality; validation is the fair comparison.", "Models with training " + mc + " above 0.95: " + (", ".join(f"{k} ({v:.3f})" for k, v in tc.items() if k != "Baseline" and v > 0.95) or "none") + "." if hib else None))
    nb.md("### Validation performance comparison")
    nb.code("models_valid_comp_df = pd.concat([" + ", ".join(f"{SHORT[n]}_valid_perf.T" for n in names) + "], axis=1)\nmodels_valid_comp_df.columns = " + repr([PRETTY[n] for n in names]) + "\nprint('Validation performance comparison:')\nmodels_valid_comp_df")
    vc_ = ns["models_valid_comp_df"].loc[mc].drop("Baseline"); best_b = vc_.idxmax() if hib else vc_.idxmin()
    nb.md(obs(f"On validation, the best default model by {mc} is **{best_b}** ({vc_[best_b]:.3f}); ranking: " + ", ".join(f"{k} {v:.3f}" for k, v in vc_.sort_values(ascending=not hib).items()) + ".",
              "All models are then tuned to see whether hyperparameter search improves them."))

    # ------------------------------------------------------------------ Tuning
    nb.md("# **Hyperparameter Tuning**")
    folds = cfg["cv_folds"]; n_search = plan.search_iterations or cfg["search_iterations"]
    nb.md(f"Each model's hyperparameters were searched with **randomized search ({n_search} draws) and {folds}-fold cross-validation** on the training set, scored by `{pm}`. "
          f"Cross-validation follows the split strategy (`{plan.split_strategy.type}`), so folds respect time order, groups, or class balance exactly like the main split.\n\n"
          "The search was run by the Worker agent (its exact code is in `iter_%d/worker/code/`). Below, the best parameters it found are applied directly, which reproduces the Worker's models. Set `RUN_SEARCH = True` in the next cell to re-run the search yourself." % it)
    nb.code(T(f"""
        RUN_SEARCH = False      # True re-runs RandomizedSearchCV here (slower); False uses the parameters the Worker found
        {cv_code(plan, folds)}
        cv_splits = list(cv.split(X_train, y_train, groups))

        def rerun_search(pipe, grid, n_iter={n_search}):
            grid = {{'model__' + k: v for k, v in grid.items()}}
            size = int(np.prod([len(v) for v in grid.values()]))
            s = RandomizedSearchCV(pipe, grid, n_iter=min(n_iter, size), scoring=SCORING, cv=cv_splits, random_state=SEED, refit=True, n_jobs=1)
            return s.fit(X_train, y_train)"""))
    for m in mnames:
        v = SHORT[m]; r = results[m]; space = next(x.hyperparameter_space for x in plan.models if x.name == m)
        nb.md(f"## {PRETTY[m]}")
        if not space:
            nb.md(f"{PRETTY[m]} has no hyperparameters to tune in this plan, so the default model above is also its final version.")
            nb.code(f"{v}_tuned = {v}\n{v}_tuned_train_perf, {v}_tuned_valid_perf = {v}_train_perf, {v}_valid_perf")
            nb.md(obs("Unchanged from the default model."))
            continue
        nb.md(f"Search space for {PRETTY[m]}:")
        nb.code(f"{v}_param_grid = {json.dumps(space, default=str) if False else repr(space)}\n{v}_best_params = {r.best_params!r}   # found by the Worker's search\n"
                f"print('CV {pm}: mean = {r.cv_scores_mean if r.cv_scores_mean is not None else float('nan'):.4f}, std = {r.cv_scores_std if r.cv_scores_std is not None else float('nan'):.4f}')\n{v}_best_params")
        nb.md(obs(f"Best parameters: `{r.best_params}`.", f"Cross-validated {mc} on the training folds: {r.cv_scores_mean:.3f} +/- {r.cv_scores_std:.3f}." if r.cv_scores_mean is not None else None))
        nb.md(f"Retrain {PRETTY[m]} on the full training set with the best parameters and evaluate it.")
        pstr = "".join(f", {k}={val!r}" for k, val in r.best_params.items())
        perf_cell(f"{v}_tuned", models_clf[m].format(p=pstr), PRETTY[m])
        tr, va = ns[f"{v}_tuned_train_perf"][mc].iat[0], ns[f"{v}_tuned_valid_perf"][mc].iat[0]; d0 = ns[f"{v}_valid_perf"][mc].iat[0]
        cvm = r.cv_scores_mean
        nb.md(obs(f"Tuned {mc}: training {tr:.3f}, validation {va:.3f}: {gap_text(tr, va)}.",
                  (f"Tuning improved validation {mc} from {d0:.3f} to {va:.3f}." if better(va, d0) else f"Tuning left validation {mc} unchanged at {va:.3f}." if abs(va - d0) < 5e-4 else
                   f"Tuning lowered validation {mc} from {d0:.3f} to {va:.3f}: parameters are chosen by cross-validation on training folds, so they need not win on one particular validation split."),
                  (f"Validation {mc} ({va:.3f}) is {'above' if va > cvm else 'below'} the cross-validated estimate ({cvm:.3f})" + (" by more than one CV standard deviation, so the validation split is " + ("easier" if (va > cvm) == hib else "harder") + " than the training folds." if r.cv_scores_std and abs(va - cvm) > r.cv_scores_std else ".")) if cvm is not None else None))

    # ------------------------------------------------------------------ Final selection
    nb.md("# **Final Model Selection**\n\n### Training performance comparison (default vs tuned)")
    allv = [("baseline", "baseline")] + [(f"{SHORT[m]}", PRETTY[m]) for m in mnames] + [(f"{SHORT[m]}_tuned", PRETTY[m] + " (tuned)") for m in mnames]
    nb.code("models_train_comp_df = pd.concat([" + ", ".join(f"{a}_train_perf.T" if not a.endswith('_tuned') else f"{a}_train_perf.T" for a, _ in allv) + "], axis=1)\nmodels_train_comp_df.columns = " + repr([b for _, b in allv]) + "\nmodels_train_comp_df")
    tc2 = ns["models_train_comp_df"].loc[mc]
    nb.md(obs("Training " + mc + " (default -> tuned): " + ", ".join(f"{PRETTY[m]} {tc2[PRETTY[m]]:.3f} -> {tc2[PRETTY[m] + ' (tuned)']:.3f}" for m in mnames) + ".",
              "A drop in training score after tuning, with validation unchanged or higher, means tuning reduced overfitting."))
    nb.md("### Validation performance comparison (default vs tuned)")
    nb.code("models_valid_comp_df = pd.concat([" + ", ".join(f"{a}_valid_perf.T" for a, _ in allv) + "], axis=1)\nmodels_valid_comp_df.columns = " + repr([b for _, b in allv]) + "\nmodels_valid_comp_df")
    vv = ns["models_valid_comp_df"].loc[mc].drop("baseline"); bestv = vv.idxmax() if hib else vv.idxmin()
    nb.md(obs("Validation " + mc + " ranking: " + ", ".join(f"{k} {x:.3f}" for k, x in vv.sort_values(ascending=not hib).head(6).items()) + ".", f"Top scorer on validation: **{bestv}** ({vv[bestv]:.3f})."))
    best_name = fin.best_model; bv_ = SHORT.get(best_name, best_name)
    nb.md("### Selecting the final model\n\n1. Review baseline and tuned models on the chosen metric.\n2. Prefer the **simplest** model whose score is within one standard error of the best (the Reviewer's practicality rule), and one that generalises (small train-validation gap).\n3. Assign it as the final model.")
    nb.code(f"best_model = {bv_}_tuned\nprint('Final model:', {PRETTY.get(best_name, best_name)!r})\nprint(best_model.named_steps['model'].get_params())")
    pr = [f for f in fin.findings if f.check == "practicality"]
    nb.md(obs(f"The Reviewer selected **{PRETTY.get(best_name, best_name)}** with validation {mc} = {fin.validation_metric:.4f}.",
              pr[0].evidence if pr else ("It is also the top validation scorer." if PRETTY.get(best_name, best_name) in (bestv, bestv.replace(" (tuned)", "")) else "It was chosen over the raw top scorer because its score is within one standard error of the best, with lower complexity.")))
    nb.md("## Feature Importance\n\nPermutation importance on the validation set: how much the score drops when a feature's values are shuffled. It works for every model type.")
    nb.code(T("""
        pi = permutation_importance(best_model, X_valid, y_valid, n_repeats=5, random_state=SEED, scoring=SCORING)
        imp = pd.Series(pi.importances_mean, index=X_valid.columns).sort_values(ascending=False)
        imp.head(15).sort_values().plot.barh(figsize=(7, 5), color='#4c78a8'); plt.title('Permutation importance (validation)'); plt.xlabel('drop in score when shuffled'); plt.tight_layout(); plt.show()
        imp.head(10).round(4).to_frame('importance')"""))
    imp = ns["imp"]; topi = imp.head(3)
    nb.md(obs("Most influential features: " + ", ".join(f"`{k}` ({v:.3f})" for k, v in topi.items()) + ".",
              f"{int((imp <= 0).sum())} feature(s) have zero or negative importance, so removing them would not hurt this model." if (imp <= 0).any() else None,
              "These are the same features that showed the strongest relationship with the target in the EDA." if set(topi.index) & set(A.head(5).feature) else "Importance differs from the univariate ranking, which usually means interactions or correlated features matter."))
    facts_imp = [f"`{k}` ({v:.3f})" for k, v in topi.items()]

    # holdout record
    nb.md("## Final Model Holdout Performance\n\nThe holdout is evaluated **only by the Reviewer agent, at most once per iteration**, so this notebook shows the Reviewer's recorded result instead of computing it again.")
    hold_log = None
    hp = Path(run_dir) / "holdout_evaluations.jsonl"
    if hp.exists():
        for line in hp.read_text().splitlines():
            e = json.loads(line)
            if e["iteration"] == it: hold_log = e
    if hold_log:
        hm = hold_log["metrics"]
        tbl = "| metric | holdout |\n| --- | --- |\n" + "\n".join(f"| {k} | {v:.4f} |" for k, v in hm.items())
        nb.md(tbl)
        if hold_log.get("confusion_matrix"):
            nb.code(f"cm = np.array({hold_log['confusion_matrix']})\nlabels_h = {hold_log['labels']!r}\nannot = np.asarray([f'{{v:d}}\\n{{v / cm.sum():.1%}}' for v in cm.flatten()]).reshape(cm.shape)\n"
                    "plt.figure(figsize=(5, 3.6)); sns.heatmap(cm, annot=annot, fmt='', cmap='Blues', xticklabels=labels_h, yticklabels=labels_h, cbar=False)\nplt.ylabel('True label'); plt.xlabel('Predicted label'); plt.title('Holdout (recorded by the Reviewer)'); plt.tight_layout(); plt.show()")
        hv = hm.get(pm); vv_ = fin.validation_metric
        nb.md(obs(f"Holdout {mc} = {hv:.3f} versus validation {vv_:.3f} (difference {hv - vv_:+.3f}) on {hold_log.get('n_rows', ns['n_holdout']):,} rows.",
                  "A holdout this small is noisy: a few rows change the score noticeably." if ns["n_holdout"] < 300 else None,
                  ("The gap is large: validation was optimistic, which often happens when hyperparameters and the model choice are tuned on the validation set." if abs(hv - vv_) > 0.05 else "Validation and holdout agree closely."),
                  (f"The holdout {'meets' if (hv >= thr if hib else hv <= thr) else 'misses'} the success criterion ({mc} {'>=' if hib else '<='} {thr})." if thr is not None else None)))
    else:
        nb.md(obs("The holdout was **not evaluated** in this iteration: " + ("validation did not meet the success criterion." if not fin.meets_criteria else "blocking Reviewer findings or standing-lesson requests had to be resolved first.") + " This protects the holdout from being used to steer the search."))

    # ------------------------------------------------------------------ Reviewer & Benchmarker
    nb.md("# **Reviewer and Benchmarker Assessment**")
    sev = {"critical": 0, "warning": 1, "info": 2}
    fl = "\n".join(f"| {f.severity.value} | {f.check} | {f.evidence} |" for f in sorted(fin.findings, key=lambda f: sev[f.severity.value]))
    nb.md(f"## Reviewer verdict: **{fin.verdict.value}**\n\n| severity | check | evidence |\n| --- | --- | --- |\n{fl}")
    if rec.worker.reference_baselines:
        rows_ = [(r.name, r.cv_dev_mean, r.cv_dev_std, "tuned") for r in rec.worker.results if r.name != "baseline" and r.cv_dev_mean is not None]
        rows_ += [(f"{b['name']} (untuned default)", b.get("cv_dev_mean"), b.get("cv_dev_std"), "default") for b in rec.worker.reference_baselines if b.get("cv_dev_mean") is not None]
        rows_.sort(key=lambda t: -t[1] if hib else t[1])
        tb = "\n".join(f"| {n} | {m:.4f} | {sd:.4f} | {k} |" for n, m, sd, k in rows_)
        nb.md(f"## Cross-validated comparison with untuned default models\n\nEvery model is scored by repeated cross-validation over all non-holdout rows, which is steadier than the single validation split used above. The tuned models keep the parameters found on the training rows, so their scores are slightly optimistic.\n\n| model | CV {mc} | std | kind |\n| --- | --- | --- | --- |\n{tb}\n\n"
              + obs(*([f"Team model beats the best untuned default by {bm.margin_over_best_default:+.4f} {mc}" + (" (clearly)." if bm.beats_default_baselines else " (within noise), so extra tuning is buying little.")] if (bm := rec.benchmark) and bm.margin_over_best_default is not None else [])))
    if fin.change_requests:
        nb.md("### Change requests sent to the Planner for the next iteration\n\n" + "\n".join(f"- `{c.action}` (from {c.source}): {c.detail}" for c in fin.change_requests))
    else:
        nb.md("### Change requests\n\nNone.")
    if (cr := rec.critique) and cr.status != "skipped":
        body = [f"*Advisory second opinion from an LLM ({cr.model or 'model'}); it cannot approve or block. Status: `{cr.status}`.*"] + ([f"Error: {cr.error}"] if cr.error else [])
        body += [f"- **{f.severity.value}** {f.check.removeprefix('llm_critic:')}: {f.evidence}" for f in cr.concerns]
        body += [f"- Suggested `{s.action}`: {s.detail}" for s in cr.suggested_changes] + [f"- Cancelled rule request `{k.action}`: {k.reason}" for k in cr.cancelled]
        body += [f"- Guardrail: {r}" for r in cr.rejected] + ([f"\n**Domain notes.** {cr.domain_notes}"] if cr.domain_notes else [])
        nb.md("### LLM critic\n\n" + "\n".join(body))
    if fin.lessons_applied: nb.md(f"### Standing lessons applied by the Reviewer\n\n" + "\n".join(f"- `{l}`" for l in fin.lessons_applied))
    nb.md(f"## Benchmarker (status: `{bm.status}`)")
    if bm.status == "ok":
        nl = "\n".join(f"| [{n.title or n.ref}]({n.url}) | {n.author} | {n.score if n.score is not None else 'n/a'} | {', '.join(n.techniques) or '-'} |" for n in bm.reference_notebooks)
        nb.md(f"Top-voted public notebooks for this dataset were analysed locally (only technique tags, scores, author and URL are kept; no code is copied).\n\n| notebook | author | score | techniques detected |\n| --- | --- | --- | --- |\n{nl}\n\n"
              f"- Team percentile vs reference scores: {bm.team_percentile if bm.team_percentile is not None else 'n/a (no comparable scores parsed)'}\n- Techniques top notebooks use that this plan lacks: {bm.techniques_missed or 'none'}\n"
              f"- Techniques unique to this team: {bm.techniques_unique_to_team or 'none'}\n- Split matches consensus: {bm.split_matches_consensus}\n- Reviewer audit: {bm.reviewer_audit.model_dump()}\n"
              f"- Lessons proposed: {[l.id + ' (' + l.status + ')' for l in bm.lessons] or 'none'}")
    else:
        nb.md(f"Benchmark {bm.status}: {'; '.join(bm.notes) or 'no details'}.")

    # ------------------------------------------------------------------ Business insights
    nb.md("# **Business Insights and Recommendations**\n\n*Written automatically from this iteration's evidence; review before presenting.*\n\n## Business Insights")
    ins = []
    b0 = ns["baseline_valid_perf"][mc].iat[0]
    ins.append(f"**Model skill.** The selected {PRETTY.get(best_name, best_name)} reaches validation {mc} {fin.validation_metric:.3f} against {b0:.3f} for the {'majority-class' if clf else 'mean'} baseline."
               + (f" On the holdout it scores {hold_log['metrics'].get(pm):.3f}." if hold_log else " The holdout was not evaluated this iteration."))
    if thr is not None:
        hv_ = hold_log["metrics"].get(pm) if hold_log else None
        ins.append(f"**Success criterion.** Target: {mc} {'>=' if hib else '<='} {thr}. " + (f"Holdout result {hv_:.3f}: {'met' if (hv_ >= thr if hib else hv_ <= thr) else 'not met'}." if hv_ is not None else
                   f"Validation {fin.validation_metric:.3f} {'meets' if fin.meets_criteria else 'does not meet'} it, and the holdout was not used to confirm."))
    ins.append("**What drives the prediction.** The model relies most on " + ", ".join(facts_imp) + ". The EDA found the strongest raw relationships with the target in: " + "; ".join(facts[:4]) + ".")
    if hold_log:
        gp = hold_log["metrics"].get(pm) - fin.validation_metric
        ins.append(f"**Reliability.** Validation and holdout differ by {gp:+.3f} {mc}; expect real-world performance closer to the holdout figure, which the model was not tuned on.")
    if clf and prof.get("minority_fraction", 1) < 0.2:
        ins.append(f"**Imbalance.** Only {pct(prof['minority_fraction'])} of rows are in the minority class, so accuracy overstates quality; judge the model on recall/precision for that class.")
    nb.md("\n\n".join(f"- {x}" for x in ins))
    nb.md("## Recommendations")
    rec_ = []
    if fin.verdict.value == "APPROVED":
        rec_.append("**Pilot before relying on it.** The Reviewer approved this model, but run it alongside the current process and compare its outputs with real outcomes before changing decisions.")
    else:
        rec_.append(f"**Not approved yet ({fin.verdict.value}).** " + ("Next iteration will apply: " + "; ".join(c.detail for c in fin.change_requests[:3]) + "." if fin.change_requests else "No further automatic changes were available."))
    if hold_log and ns["n_holdout"] < 300:
        rec_.append(f"**Get more data or use repeated cross-validation.** The holdout has only {ns['n_holdout']} rows, so a single score is noisy.")
    if hold_log and abs(hold_log["metrics"].get(pm) - fin.validation_metric) > 0.05:
        rec_.append("**Treat validation scores with caution.** Model and hyperparameter choice were tuned on the validation set; score on fresh data with cross-validation over all non-holdout rows.")
    if clf and prof.get("minority_fraction", 1) < 0.2:
        rec_.append("**Choose the decision threshold from business costs.** For rare outcomes the default 0.5 cut-off is rarely optimal; tune it using the relative cost of missed cases versus false alarms.")
    if bm.status == "ok" and bm.techniques_missed:
        rec_.append("**Try what top public solutions do.** " + ", ".join(bm.techniques_missed) + " appear in the benchmark notebooks but not in this plan.")
    if not ms.empty:
        imputed = [i for i in ms.index if i in feats]; dropped_ = [i for i in ms.index if i not in feats]
        rec_.append("**Improve data capture.** " + (("Missing values in " + ", ".join(f"`{i}`" for i in imputed[:4]) + " were imputed. ") if imputed else "") + (("`" + "`, `".join(dropped_[:3]) + "` had too many gaps and were dropped. ") if dropped_ else "") + "Capturing them reliably would remove a source of noise.")
    rec_.append("**Monitor and retrain.** Track the primary metric on new data and retrain when it falls below the agreed level.")
    nb.md("\n\n".join(f"- {x}" for x in rec_))

    nb.save(out_path)
    global LAST_NS; LAST_NS = ns      # exposed for debugging and tests
    return nb.errors
