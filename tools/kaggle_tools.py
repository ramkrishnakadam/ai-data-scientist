"""Kaggle access via the official CLI (stable across kaggle package versions).
Only the Planner and Benchmarker import this module."""
from __future__ import annotations
import csv, io, json, os, shutil, subprocess, sys, time
from pathlib import Path
from typing import Callable, Optional


class KaggleError(RuntimeError):
    pass


class KaggleCredentialsMissing(KaggleError):
    pass


class KaggleRulesNotAccepted(KaggleError):
    pass


def check_credentials() -> None:
    home = Path.home() / ".kaggle"
    if (os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")) or os.getenv("KAGGLE_API_TOKEN") \
            or (home / "kaggle.json").exists() or (home / "access_token").exists():
        return
    raise KaggleCredentialsMissing(
        "Kaggle credentials not found. Create an API token at https://www.kaggle.com/settings and either save it "
        "to ~/.kaggle/kaggle.json (chmod 600) or export KAGGLE_USERNAME and KAGGLE_KEY.")


def _cli(args: list[str], retries: int = 4, runner: Optional[Callable] = None) -> str:
    """Run a kaggle CLI command with exponential backoff on rate limits."""
    check_credentials()
    cmd = [sys.executable, "-m", "kaggle.cli", *args] if shutil.which("kaggle") is None else ["kaggle", *args]
    delay = 2.0
    for attempt in range(retries + 1):
        p = (runner or subprocess.run)(cmd, capture_output=True, text=True, timeout=600)
        out = (p.stdout or "") + (p.stderr or "")
        if p.returncode == 0:
            return p.stdout
        low = out.lower()
        if "403" in low and ("rules" in low or "accept" in low or "forbidden" in low):
            raise KaggleRulesNotAccepted(
                "Kaggle refused access (403). If this is a competition/restricted dataset, accept its rules on the "
                "website first, e.g. https://www.kaggle.com/competitions/<name>/rules or the dataset page, then rerun.\n" + out[-300:])
        if ("429" in low or "rate" in low or "timed out" in low) and attempt < retries:
            time.sleep(delay); delay *= 2; continue
        raise KaggleError(f"kaggle {' '.join(args)} failed: {out[-500:]}")
    raise KaggleError("unreachable")


def _slug_dir(slug: str, cache_dir: str) -> Path:
    return Path(cache_dir) / slug.replace("/", "__")


def download_dataset(slug: str, cache_dir: str = "data") -> Path:
    """Download + unzip to data/<slug>/, cached."""
    d = _slug_dir(slug, cache_dir)
    if d.exists() and any(d.iterdir()):
        return d
    d.mkdir(parents=True, exist_ok=True)
    try:
        _cli(["datasets", "download", "-d", slug, "-p", str(d), "--unzip"])
    except Exception:
        shutil.rmtree(d, ignore_errors=True); raise
    return d


def search_datasets(query: str, top: int = 10) -> list[dict]:
    out = _cli(["datasets", "list", "-s", query, "--sort-by", "votes", "--csv", "--file-type", "csv"])
    rows = list(csv.DictReader(io.StringIO(out)))
    def num(r, *keys):
        for k in keys:
            try: return float(r.get(k) or 0)
            except ValueError: pass
        return 0.0
    for r in rows:
        r["_votes"] = num(r, "voteCount", "votes"); r["_usability"] = num(r, "usabilityRating", "usability")
    rows.sort(key=lambda r: (r["_votes"], r["_usability"]), reverse=True)
    return rows[:top]


def pick_dataset(query: str) -> tuple[str, str]:
    rows = search_datasets(query)
    if not rows:
        raise KaggleError(f"No Kaggle datasets found for '{query}'")
    r = rows[0]; slug = r.get("ref") or r.get("slug")
    return slug, f"Picked {slug}: most votes ({r['_votes']:.0f}) among {len(rows)} matches, usability {r['_usability']:.2f}"


def list_notebooks(slug: str, sort_by: str = "voteCount", top: int = 10) -> list[dict]:
    out = _cli(["kernels", "list", "--dataset", slug, "--sort-by", sort_by, "--page-size", str(top), "--csv"])
    return list(csv.DictReader(io.StringIO(out)))[:top]


def pull_notebook(ref: str, dest: str = "data/notebooks") -> Path:
    """Pull for local analysis only. Never republish."""
    d = Path(dest) / ref.replace("/", "__")
    if d.exists() and any(d.iterdir()):
        return d
    d.mkdir(parents=True, exist_ok=True)
    _cli(["kernels", "pull", ref, "-p", str(d)])
    return d


def find_data_file(d: Path) -> Path:
    files = [p for p in d.rglob("*") if p.suffix.lower() in (".csv", ".parquet")]
    if not files:
        raise KaggleError(f"No CSV/Parquet files found in {d}")
    return max(files, key=lambda p: p.stat().st_size)
