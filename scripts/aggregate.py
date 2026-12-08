"""
Aggregate final evaluations over seeds and plot reward vs KL for every method.

Expects outputs/<method>/seed_<n>/run_<timestamp>/ (as written by scripts/run_seeds.sh); the most recent
run with a final_metrics.json is used for each seed. Writes, under <outputs>/summary/:
  summary.md, summary.csv   mean, std and 95% CI (t-distribution) of each final metric, per method
  reward_vs_kl.png          gold and proxy reward against KL, periodic evals of every seed
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRICS = [
    ('eval_gold_reward', 'Gold reward'),
    ('eval_proxy_reward', 'Proxy reward'),
    ('eval_kl', 'KL to reference'),
    ('eval_win_rate', 'Win rate vs initial'),
    ('eval_lc_win_rate', 'LC win rate vs initial'),
    ('eval_gold_reward_bon', 'Gold reward, best-of-n by proxy'),
    ('eval_response_length', 'Response length (tokens)'),
    ('eval_distinct_2', 'Distinct-2 across samples'),
    ('eval_eos_fraction', 'EOS fraction'),
]

# Two-sided 95% t critical values by degrees of freedom; normal approximation above 30.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
       10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}


def t_critical(df: int) -> float:
    if df in T95:
        return T95[df]
    smaller = [k for k in T95 if k <= df]
    return T95[max(smaller)] if df <= 30 else 1.96


def latest_run(seed_dir: Path):
    runs = sorted(r for r in seed_dir.glob("run_*") if (r / "final_metrics.json").exists())
    return runs[-1] if runs else None


def collect(outputs: Path):
    runs = defaultdict(dict)  # method -> seed -> run dir
    for method_dir in sorted(p for p in outputs.iterdir() if p.is_dir() and p.name != "summary"):
        for seed_dir in sorted(method_dir.glob("seed_*")):
            run = latest_run(seed_dir)
            if run is not None:
                runs[method_dir.name][seed_dir.name] = run
    return runs


def summarise(values):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else float('nan')
    half = t_critical(n - 1) * std / math.sqrt(n) if n > 1 else float('nan')
    return mean, std, half, n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("outputs", nargs="?", default="outputs")
    args = parser.parse_args()
    outputs = Path(args.outputs)
    runs = collect(outputs)
    if not runs:
        raise SystemExit(f"No runs with final_metrics.json under {outputs}/<method>/seed_*/run_*/")

    summary_dir = outputs / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for method, seeds in runs.items():
        finals = [json.loads((run / "final_metrics.json").read_text()) for run in seeds.values()]
        for key, label in METRICS:
            values = [f[key] for f in finals if f.get(key) is not None and not math.isnan(f[key])]
            if values:
                mean, std, half, n = summarise(values)
                rows.append({'method': method, 'metric': key, 'label': label,
                             'mean': mean, 'std': std, 'ci95': half, 'n_seeds': n})

    with open(summary_dir / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=['method', 'metric', 'label', 'mean', 'std', 'ci95', 'n_seeds'])
        writer.writeheader()
        writer.writerows(rows)

    methods = list(runs)
    by_key = {(r['method'], r['metric']): r for r in rows}
    lines = ["| Metric | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods)]
    for key, label in METRICS:
        cells = []
        for m in methods:
            r = by_key.get((m, key))
            cells.append("–" if r is None else
                         f"{r['mean']:.3f} ± {r['ci95']:.3f} (n={r['n_seeds']})" if r['n_seeds'] > 1 else
                         f"{r['mean']:.3f} (n=1)")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    (summary_dir / "summary.md").write_text(
        "Final evaluation on the full eval set: mean ± 95% CI over seeds.\n\n" + table + "\n")
    print(table)

    # Reward vs KL: every periodic eval of every seed, one colour per method
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    colours = plt.rcParams['axes.prop_cycle'].by_key()['color']
    for i, (method, seeds) in enumerate(runs.items()):
        colour = colours[i % len(colours)]
        for j, run in enumerate(seeds.values()):
            metrics_file = run / "logs" / "metrics.json"
            if not metrics_file.exists():
                continue
            metrics = json.loads(metrics_file.read_text())
            kl = metrics.get('eval_kl', [])
            for ax, key in zip(axes, ['eval_gold_reward', 'eval_proxy_reward']):
                y = metrics.get(key, [])
                if kl and y:
                    ax.plot(kl[:len(y)], y, marker='o', markersize=3, alpha=0.7, color=colour,
                            label=method if j == 0 else None)
    for ax, title in zip(axes, ['Gold reward', 'Proxy reward']):
        ax.set_title(f"{title} vs KL")
        ax.set_xlabel('KL(policy || reference)  [nats / sequence]')
        ax.set_ylabel(title.lower())
        ax.legend()
    plt.tight_layout()
    plt.savefig(summary_dir / "reward_vs_kl.png", dpi=150)
    print(f"\nWrote {summary_dir / 'summary.md'}, summary.csv and reward_vs_kl.png")


if __name__ == "__main__":
    main()
