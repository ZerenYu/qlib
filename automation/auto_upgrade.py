"""Auto-run for upgrading the production trading strategy.

Pipeline
--------
1. Init qlib using the data config.
2. Resolve the last-N trading days window from the qlib calendar.
3. Build the dataset (data layer) once and train the model.
4. Backtest each candidate strategy (strategy layer) on the same window.
5. Compare candidates against the saved champion and promote the winner.

The data layer (automation/config/data.yaml) and strategy layer
(automation/config/strategy.yaml) are intentionally separate so that
strategy changes do not require touching the data definition.

Usage:
    python -m automation.auto_upgrade
    python -m automation.auto_upgrade --test-days 30 --metric "excess_return_with_cost.information_ratio"
"""
from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import yaml

import qlib
from qlib.data import D
from qlib.utils import init_instance_by_config
from qlib.workflow import R
from qlib.workflow.record_temp import PortAnaRecord, SigAnaRecord, SignalRecord


REPO_ROOT = Path(__file__).resolve().parent.parent
AUTO_DIR = REPO_ROOT / "automation"
RESULTS_DIR = AUTO_DIR / "results"
CHAMPION_FILE = RESULTS_DIR / "champion.json"
HISTORY_FILE = RESULTS_DIR / "history.jsonl"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)


def resolve_window(test_days: int, valid_days: int = 60) -> tuple[str, str, str, str, str]:
    """Return (train_end, valid_start, valid_end, test_start, test_end) as ISO dates.

    Anchored one trading day before the last calendar entry — qlib's backtest
    looks up calendar[idx+1] for the next-day open, so test_end must have a
    successor. We use cal[-2] as test_end and cal[-test_days-1] as test_start.
    """
    cal = D.calendar()
    if len(cal) < test_days + valid_days + 30:
        raise RuntimeError(f"Calendar too short: {len(cal)} days")
    test_end = cal[-2]
    test_start = cal[-test_days - 1]
    valid_end = cal[-test_days - 2]
    valid_start = cal[-test_days - valid_days - 1]
    train_end = cal[-test_days - valid_days - 2]
    fmt = lambda d: pd.Timestamp(d).strftime("%Y-%m-%d")
    return fmt(train_end), fmt(valid_start), fmt(valid_end), fmt(test_start), fmt(test_end)


def build_dataset(data_cfg: dict, train_end: str, valid_start: str, valid_end: str,
                  test_start: str, test_end: str):
    handler_cfg = deepcopy(data_cfg["handler"])
    handler_cfg["kwargs"]["end_time"] = test_end
    handler_cfg["kwargs"]["fit_end_time"] = train_end

    dataset_cfg = {
        "class": "DatasetH",
        "module_path": "qlib.data.dataset",
        "kwargs": {
            "handler": handler_cfg,
            "segments": {
                "train": [handler_cfg["kwargs"]["start_time"], train_end],
                "valid": [valid_start, valid_end],
                "test": [test_start, test_end],
            },
        },
    }
    return init_instance_by_config(dataset_cfg)


def run_candidate(candidate: dict, model, dataset, backtest_cfg: dict,
                  benchmark: str, test_start: str, test_end: str,
                  experiment: str) -> dict[str, Any]:
    """Backtest one candidate strategy and return its flat metrics dict."""
    strategy_cfg = {
        "class": candidate["class"],
        "module_path": candidate["module_path"],
        "kwargs": {**candidate["kwargs"], "signal": (model, dataset)},
    }
    port_cfg = {
        "executor": {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
        },
        "strategy": strategy_cfg,
        "backtest": {
            "start_time": test_start,
            "end_time": test_end,
            "account": backtest_cfg["account"],
            "benchmark": benchmark,
            "exchange_kwargs": backtest_cfg["exchange_kwargs"],
        },
    }

    # qlib's gbdt fit logs via R.log_metrics, leaving an mlflow run open.
    # Close it so each candidate gets a clean recorder of its own.
    while mlflow.active_run() is not None:
        mlflow.end_run()

    with R.start(experiment_name=experiment, recorder_name=candidate["name"]):
        recorder = R.get_recorder()
        SignalRecord(model, dataset, recorder).generate()
        SigAnaRecord(recorder).generate()
        PortAnaRecord(recorder, port_cfg, "day").generate()
        metrics = recorder.list_metrics()

    return {"name": candidate["name"], "kwargs": candidate["kwargs"], "metrics": metrics}


def get_metric(result: dict, metric_path: str) -> float:
    """Read a metric from the (flat) metrics dict, returning -inf if missing.

    qlib's recorder.list_metrics() returns a flat dict whose keys can contain
    literal dots, e.g. ``1day.excess_return_without_cost.information_ratio``.
    We try a flat lookup first, then fall back to nested-dict traversal for
    the rare case where a recorder logs a real dict.
    """
    metrics = result["metrics"]
    if metric_path in metrics:
        try:
            return float(metrics[metric_path])
        except (TypeError, ValueError):
            return float("-inf")
    node: Any = metrics
    for key in metric_path.split("."):
        if isinstance(node, dict) and key in node:
            node = node[key]
        else:
            return float("-inf")
    try:
        return float(node)
    except (TypeError, ValueError):
        return float("-inf")


def load_champion() -> dict | None:
    if CHAMPION_FILE.exists():
        return json.loads(CHAMPION_FILE.read_text())
    return None


def save_champion(record: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CHAMPION_FILE.write_text(json.dumps(record, indent=2, default=str))


def append_history(record: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with HISTORY_FILE.open("a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default=str(AUTO_DIR / "config" / "data.yaml"))
    parser.add_argument("--strategy-config", default=str(AUTO_DIR / "config" / "strategy.yaml"))
    parser.add_argument("--test-days", type=int, default=30)
    parser.add_argument("--valid-days", type=int, default=60)
    parser.add_argument("--metric", default=None,
                        help="Dotted metric path; overrides selection_metric in strategy.yaml")
    parser.add_argument("--experiment", default="auto_upgrade")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print resolved config and exit without training/backtesting")
    args = parser.parse_args()

    data_cfg = load_yaml(Path(args.data_config))
    strat_cfg = load_yaml(Path(args.strategy_config))
    metric_path = args.metric or strat_cfg["selection_metric"]

    qlib.init(
        provider_uri=data_cfg["qlib_init"]["provider_uri"],
        region=data_cfg["qlib_init"]["region"],
    )

    train_end, valid_start, valid_end, test_start, test_end = resolve_window(
        args.test_days, args.valid_days,
    )
    print(f"[auto_upgrade] window: train<= {train_end} | valid {valid_start}..{valid_end} "
          f"| test {test_start}..{test_end}")

    if args.dry_run:
        print(json.dumps({
            "data_config": str(args.data_config),
            "strategy_config": str(args.strategy_config),
            "train_end": train_end, "valid": [valid_start, valid_end],
            "test": [test_start, test_end],
            "candidates": [c["name"] for c in strat_cfg["candidates"]],
            "metric": metric_path,
        }, indent=2))
        return 0

    dataset = build_dataset(data_cfg, train_end, valid_start, valid_end, test_start, test_end)
    model = init_instance_by_config(strat_cfg["model"])
    print("[auto_upgrade] training model on data up to", train_end)
    model.fit(dataset)

    results = []
    for cand in strat_cfg["candidates"]:
        print(f"[auto_upgrade] backtesting candidate: {cand['name']}")
        results.append(run_candidate(
            cand, model, dataset, strat_cfg["backtest"],
            data_cfg["benchmark"], test_start, test_end, args.experiment,
        ))

    for r in results:
        r["score"] = get_metric(r, metric_path)
    results.sort(key=lambda r: r["score"], reverse=True)

    champion = load_champion()
    challenger = results[0]
    promoted = champion is None or challenger["score"] > champion.get("score", float("-inf"))

    run = {
        "timestamp": datetime.utcnow().isoformat(),
        "metric": metric_path,
        "test_window": [test_start, test_end],
        "candidates": [{"name": r["name"], "score": r["score"]} for r in results],
        "challenger": challenger,
        "previous_champion": champion,
        "promoted": promoted,
    }
    append_history(run)

    if promoted:
        print(f"[auto_upgrade] PROMOTED {challenger['name']} (score={challenger['score']:.4f})")
        save_champion({**challenger, "metric": metric_path,
                       "test_window": [test_start, test_end],
                       "promoted_at": datetime.utcnow().isoformat()})
    else:
        print(f"[auto_upgrade] kept champion {champion['name']} "
              f"(score={champion['score']:.4f}); challenger {challenger['name']} "
              f"score={challenger['score']:.4f}")

    print("[auto_upgrade] ranking:")
    for r in results:
        print(f"  {r['name']:<20} score={r['score']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
