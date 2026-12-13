"""Aggregate reproduction JSON files into CSV tables and comparison plots."""

import argparse
import csv
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHOD_ORDER = ["cot", "cot_sc", "mad", "mad_subjective", "mad_objective"]
METHOD_LABELS = {
    "cot": "CoT",
    "cot_sc": "CoT-SC",
    "mad": "MAD",
    "mad_subjective": "MAD-M2 (S)",
    "mad_objective": "MAD-M2 (O)",
}
FILE_RE = re.compile(
    r"^(cot_sc|mad_strict_subjective|mad_subjective|mad_objective|mad|cot)"
    r"(?:_(\d+)paths|_(\d+)agents_(\d+)rounds)?_seed(\d+)\.json$"
)


def load_runs(results_dir):
    runs = []
    for path in glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True):
        name = os.path.basename(path)
        if name.endswith("_log.json") or "debate_log" in name or "cot_log" in name:
            continue
        match = FILE_RE.match(name)
        if not match:
            continue
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if "accuracy" not in payload:
            continue
        method = match.group(1)
        usage = payload.get("token_usage_summary") or {}
        masking = payload.get("masking_statistics") or {}
        runs.append({
            "method": method,
            "label": METHOD_LABELS.get(method, method),
            "seed": int(match.group(5)),
            "paths": match.group(2),
            "agents": match.group(3),
            "rounds": match.group(4),
            "accuracy": float(payload["accuracy"]),
            "input_tokens": int(usage.get("total_input_tokens", 0)),
            "output_tokens": int(usage.get("total_output_tokens", 0)),
            "total_tokens": int(usage.get("total_tokens", 0)),
            "time_sec": float(payload.get("time_consumption", 0.0)),
            "avg_time_sec": float(payload.get("average_time_per_sample", 0.0)),
            "memories_judged": masking.get("memories_judged"),
            "memories_kept": masking.get("memories_kept"),
            "memories_masked": masking.get("memories_masked"),
            "mask_rate": masking.get("mask_rate"),
            "mean_keep_rate": masking.get("mean_keep_rate"),
            "mean_response_score": masking.get("mean_response_score"),
            "n_samples": len(payload.get("results") or []),
            "path": path,
            "payload": payload,
        })
    runs.sort(key=lambda row: (METHOD_ORDER.index(row["method"]) if row["method"] in METHOD_ORDER else 99, row["seed"]))
    return runs


def objective_check(run):
    """Confirm objective masks keep scores strictly above the per-sample median."""
    if run["method"] != "mad_objective":
        return None
    checked = matched = 0
    for result in run["payload"].get("results") or []:
        masks = result.get("mask_history") or []
        ppls = result.get("perplexity_history") or []
        if len(masks) < 2 or not ppls:
            continue
        mask = masks[1]
        scores = ppls[0]
        if not scores or not all(isinstance(bit, bool) for bit in mask):
            continue
        ordered = sorted(scores, reverse=True)
        threshold = ordered[len(scores) // 2]
        expected = [score > threshold for score in scores]
        checked += 1
        matched += int(list(expected) == list(mask))
    return {"samples_checked": checked, "samples_matched": matched}


def write_tables(runs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    summary_path = os.path.join(out_dir, "summary.csv")
    fields = [
        "method", "label", "seed", "n_samples", "accuracy", "input_tokens", "output_tokens",
        "total_tokens", "time_sec", "avg_time_sec", "memories_judged", "memories_kept",
        "memories_masked", "mask_rate", "mean_keep_rate", "mean_response_score",
    ]
    with open(summary_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow({key: run.get(key) for key in fields})

    per_sample_path = os.path.join(out_dir, "per_sample.csv")
    with open(per_sample_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["method", "seed", "id", "correct", "prediction", "ground_truth"],
        )
        writer.writeheader()
        for run in runs:
            from src.evaluator import GSM8KEval
            scorer = GSM8KEval.__new__(GSM8KEval)
            for result in run["payload"].get("results") or []:
                correct = scorer.calculate_score(result.get("pred"), result.get("ground_truth"))
                writer.writerow({
                    "method": run["method"],
                    "seed": run["seed"],
                    "id": result.get("id"),
                    "correct": correct,
                    "prediction": result.get("pred"),
                    "ground_truth": result.get("ground_truth"),
                })

    grouped = {}
    for run in runs:
        grouped.setdefault(run["method"], []).append(run)
    aggregate = []
    for method in METHOD_ORDER:
        rows = grouped.get(method) or []
        if not rows:
            continue
        aggregate.append({
            "method": method,
            "label": METHOD_LABELS.get(method, method),
            "seeds": [row["seed"] for row in rows],
            "n_samples": rows[0]["n_samples"],
            "accuracy_mean": float(np.mean([row["accuracy"] for row in rows])),
            "accuracy_std": float(np.std([row["accuracy"] for row in rows], ddof=0)),
            "total_tokens_mean": float(np.mean([row["total_tokens"] for row in rows])),
            "time_sec_mean": float(np.mean([row["time_sec"] for row in rows])),
            "mask_rate_mean": _mean_optional([row["mask_rate"] for row in rows]),
            "memories_masked_mean": _mean_optional([row["memories_masked"] for row in rows]),
            "memories_kept_mean": _mean_optional([row["memories_kept"] for row in rows]),
        })
    aggregate_path = os.path.join(out_dir, "aggregate.json")
    with open(aggregate_path, "w", encoding="utf-8") as handle:
        json.dump(aggregate, handle, indent=2)

    checks = []
    for run in runs:
        verdict = objective_check(run)
        if verdict is not None:
            checks.append({"seed": run["seed"], **verdict})
    with open(os.path.join(out_dir, "objective_mask_check.json"), "w", encoding="utf-8") as handle:
        json.dump(checks, handle, indent=2)
    return summary_path, aggregate


def _mean_optional(values):
    usable = [float(value) for value in values if value is not None]
    if not usable:
        return None
    return float(np.mean(usable))


def write_plots(aggregate, out_dir):
    if not aggregate:
        return
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    labels = [row["label"] for row in aggregate]
    x = np.arange(len(labels))

    _bar(
        x, labels,
        [row["accuracy_mean"] * 100 for row in aggregate],
        [row["accuracy_std"] * 100 for row in aggregate],
        "GSM8K accuracy (%)",
        os.path.join(fig_dir, "accuracy.png"),
        ylim=(0, 100),
    )
    _bar(
        x, labels,
        [row["total_tokens_mean"] for row in aggregate],
        None,
        "Mean total tokens",
        os.path.join(fig_dir, "tokens.png"),
    )
    _bar(
        x, labels,
        [row["time_sec_mean"] / 60 for row in aggregate],
        None,
        "Mean runtime (minutes)",
        os.path.join(fig_dir, "runtime.png"),
    )
    mask_rows = [row for row in aggregate if row["mask_rate_mean"] is not None and row["method"] != "cot"]
    if mask_rows:
        _bar(
            np.arange(len(mask_rows)),
            [row["label"] for row in mask_rows],
            [row["mask_rate_mean"] * 100 for row in mask_rows],
            None,
            "Memories masked (%)",
            os.path.join(fig_dir, "mask_rate.png"),
            ylim=(0, 100),
        )


def _bar(x, labels, values, errors, ylabel, path, ylim=None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x, values, yerr=errors, color="#4C78A8", ecolor="#333333", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", default=os.path.join("results", "reproduction"))
    args = parser.parse_args()
    runs = load_runs(args.results_dir)
    if not runs:
        print(f"No result JSON files under {args.results_dir}")
        return
    summary_path, aggregate = write_tables(runs, args.results_dir)
    write_plots(aggregate, args.results_dir)
    print(f"Wrote {summary_path}")
    for row in aggregate:
        mask = "" if row["mask_rate_mean"] is None else f", mask_rate={row['mask_rate_mean']:.3f}"
        print(
            f"{row['label']}: accuracy={row['accuracy_mean'] * 100:.1f}% "
            f"(std {row['accuracy_std'] * 100:.1f}), "
            f"tokens={row['total_tokens_mean']:.0f}, "
            f"time={row['time_sec_mean']:.1f}s{mask}"
        )


if __name__ == "__main__":
    main()
