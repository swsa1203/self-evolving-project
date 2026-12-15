"""One summary PNG and terminal statistics; no derived data files."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--expected-updates", type=int, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.jsonl.read_text().splitlines()]
    if [r["optimizer_update"] for r in rows] != list(range(1, args.expected_updates + 1)):
        raise ValueError("Missing, duplicate or unexpected optimizer updates")
    if not all(r["decomposition_pass"] for r in rows):
        raise ValueError("Decomposition gate failed: do not interpret as gradient conflict")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    steps = np.array([r["outer_step"] for r in rows])
    for ax, key in zip(axes.flat, ("pg_cosine", "total_cosine", "total_norm_ratio", "cancellation_ratio")):
        y = np.array([np.nan if r[key] is None else r[key] for r in rows])
        x = np.array([r["optimizer_update"] for r in rows]) / 4
        ax.plot(x, y, alpha=.25, linewidth=1)
        unique = np.unique(steps)
        means = [np.nanmean(y[steps == s]) if np.isfinite(y[steps == s]).any() else np.nan for s in unique]
        ax.plot(unique, means, linewidth=2)
        ax.set(xlabel="Outer step (4 optimizer updates each)", ylabel=key)
        if "cosine" in key:
            ax.axhline(0, color="black", linewidth=.5)
        for label, selected in (("all", np.ones(len(y), dtype=bool)),
                                ("step 1–20", steps <= 20), ("step 21–40", steps > 20)):
            part = y[selected]
            valid = part[np.isfinite(part)]
            stats = {"n": len(valid), "NA": int(np.isnan(part).sum())}
            if len(valid):
                stats.update(mean=float(valid.mean()), median=float(np.median(valid)),
                             min=float(valid.min()), q25=float(np.quantile(valid, .25)),
                             q75=float(np.quantile(valid, .75)), max=float(valid.max()))
                if "cosine" in key:
                    stats["negative_fraction"] = float((valid < 0).mean())
            print(key, label, json.dumps(stats))
    fig.suptitle("Original ARM2: raw loss-gradients before clipping / Adam")
    output = args.jsonl.with_name("gradient_diagnostics.png")
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
