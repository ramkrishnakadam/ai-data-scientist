"""CLI:  python main.py --data file.csv --target y --goal "..." --metric f1 --threshold 0.85
        python main.py --kaggle blastchar/telco-customer-churn --goal "predict churn" --metric f1 --threshold 0.6"""
import argparse, sys
from graph import load_config, run
from schemas import UserRequest

ap = argparse.ArgumentParser()
ap.add_argument("--data"); ap.add_argument("--kaggle", help="Kaggle dataset slug or plain-English topic")
ap.add_argument("--benchmark-slug", help="Kaggle slug to benchmark against when using --data")
ap.add_argument("--project-name", help="Used in the run folder name (default: from dataset)")
ap.add_argument("--business-context", help="Markdown text (or path to a .md file) for the notebook Problem Statement")
ap.add_argument("--data-dictionary", help="Path to a .md file with column descriptions")
ap.add_argument("--target"); ap.add_argument("--goal", required=True)
ap.add_argument("--metric"); ap.add_argument("--threshold", type=float)
ap.add_argument("--max-iterations", type=int); ap.add_argument("--time-budget", type=float)
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--llm", choices=["auto", "anthropic", "claude_code", "none"], help="LLM backend (default: config llm_backend)")
a = ap.parse_args()
if not (a.data or a.kaggle): ap.error("Provide --data or --kaggle")
cfg = load_config(a.config)
if a.llm: cfg["llm_backend"] = a.llm
try:
    s = run(UserRequest(dataset_path=a.data, kaggle_dataset=a.kaggle, benchmark_slug=a.benchmark_slug, project_name=a.project_name, business_context=(open(a.business_context).read() if a.business_context and __import__('os').path.exists(a.business_context) else a.business_context), data_dictionary=a.data_dictionary, target_column=a.target, user_goal=a.goal,
                        metric=a.metric, threshold=a.threshold, max_iterations=a.max_iterations or cfg["max_iterations"],
                        time_budget_minutes=a.time_budget), cfg)
except Exception as e:
    sys.exit(f"Error: {e}")
sys.exit(0 if s.final_verdict.value == "APPROVED" else 2)
