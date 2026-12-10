"""Evaluation harness: run the full loop on a suite of Kaggle datasets and write benchmark_scorecard.md.
Usage: python -m benchmarks.runner [--only slug ...]   (needs Kaggle credentials)"""
import argparse, json, time
from pathlib import Path
from graph import load_config, run
from schemas import UserRequest

SUITE = [  # slug, goal, target, metric, threshold
    ("heptapod/titanic", "predict survival", "Survived", "accuracy", 0.80),
    ("blastchar/telco-customer-churn", "predict churn", "Churn", "f1", 0.60),
    ("mlg-ulb/creditcardfraud", "detect fraud", "Class", "f1", 0.80),
    ("camnugent/california-housing-prices", "predict house value", "median_house_value", "r2", 0.80),
    ("shwetabh123/mall-customers", "segment customers", None, "silhouette", 0.30),
]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); a = ap.parse_args()
    cfg = load_config(); rows = []
    for slug, goal, tgt, metric, thr in SUITE:
        if a.only and slug not in a.only: continue
        t0 = time.time()
        try:
            s = run(UserRequest(kaggle_dataset=slug, target_column=tgt, user_goal=goal, metric=metric, threshold=thr,
                                max_iterations=cfg["max_iterations"]), cfg, log=lambda *_: None)
            last = s.history[-1]; b = last.benchmark
            rows.append(dict(slug=slug, verdict=s.final_verdict.value, iterations=len(s.history), metric=metric,
                             holdout=(last.review_final.holdout_metrics or {}).get(metric), val=last.review_final.validation_metric,
                             percentile=b.team_percentile if b else None, ref_range=b.reference_score_range if b else None,
                             lessons=len(b.lessons) if b else 0, minutes=round((time.time() - t0) / 60, 1)))
        except Exception as e:  # report failures, do not hide them
            rows.append(dict(slug=slug, verdict=f"ERROR: {e}", iterations=0, metric=metric, holdout=None, val=None, percentile=None, ref_range=None, lessons=0, minutes=round((time.time() - t0) / 60, 1)))
    stamp = time.strftime("%Y%m%d_%H%M%S"); out = Path("benchmarks/history"); out.mkdir(parents=True, exist_ok=True)
    (out / f"suite_{stamp}.json").write_text(json.dumps(rows, indent=2, default=str))
    md = ["# Benchmark scorecard", f"Run {stamp}. All datasets reported, including underperformers.", "",
          "| dataset | verdict | iters | metric | holdout | val | percentile | ref range | new lessons | min |", "|---|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['slug']} | {r['verdict']} | {r['iterations']} | {r['metric']} | {r['holdout']} | {r['val']} | {r['percentile']} | {r['ref_range']} | {r['lessons']} | {r['minutes']} |" for r in rows]
    Path("benchmark_scorecard.md").write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main()
