# Auto-Upgrade Strategy Pipeline

Backtests a set of candidate strategies against the **last 30 trading days** of
the qlib calendar and promotes the best performer over the saved champion.

## Layout — data and strategy split

```
automation/
  config/
    data.yaml         # market, instruments, handler, dataset segments
    strategy.yaml     # signal model, candidate strategies, backtest knobs
  auto_upgrade.py     # orchestrator: trains once, backtests each candidate
  run.sh              # convenience entry point
  results/
    champion.json     # current production strategy + last test score
    history.jsonl     # one record per run, append-only
```

The data layer never references strategy details, and the strategy layer
never hard-codes time windows — the runner stitches them together with the
last-30-day window resolved from the qlib calendar at runtime.

## Quick start

```bash
# Initial setup (once):
pip install pyqlib
python -c "from qlib.tests.data import GetData; GetData().qlib_data(target_dir='~/.qlib/qlib_data/cn_data', region='cn', exists_skip=True)"

# Run the upgrade pipeline:
bash automation/run.sh

# Inspect the time window without training/backtesting:
bash automation/run.sh --dry-run

# Use a different selection metric:
bash automation/run.sh --metric "1day.excess_return_without_cost.annualized_return"
```

## What it does

1. Initializes qlib with the provider URI from `config/data.yaml`.
2. Resolves the test window as the last `--test-days` (default 30) trading days
   in the calendar, with a `--valid-days` (default 60) validation buffer
   immediately before it. Training uses everything earlier.
3. Builds the dataset once from `config/data.yaml`.
4. Trains the model from `config/strategy.yaml` once.
5. For each candidate in `strategy.yaml`, runs a `SignalRecord` →
   `SigAnaRecord` → `PortAnaRecord` workflow on the last-30-days window.
6. Ranks candidates by `selection_metric` and promotes the winner if it beats
   the saved champion (or saves it as the first champion).

## Adding a new candidate strategy

Append to `candidates:` in `config/strategy.yaml`:

```yaml
- name: topk100_drop10
  class: TopkDropoutStrategy
  module_path: qlib.contrib.strategy.signal_strategy
  kwargs: {topk: 100, n_drop: 10}
```

Re-run; the pipeline will only promote it if it improves the score.

## Scheduling

To upgrade nightly, add a cron entry:

```
0 18 * * 1-5  cd /path/to/qlib && bash automation/run.sh >> automation/results/cron.log 2>&1
```

Or run it as a GitHub Actions / Airflow / Prefect step that calls `run.sh`.
