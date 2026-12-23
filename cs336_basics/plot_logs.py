"""Plot training curves from one or more log.jsonl files written by cs336_basics.train.

    uv run python -m cs336_basics.plot_logs docs/v0-baseline-log.jsonl artifacts/runs/v1/log.jsonl -o curves.png
    uv run python -m cs336_basics.plot_logs artifacts/runs/v1/log.jsonl --diagnostics -o diagnostics.png

Each file is one run, labeled by its directory name (or file name, for a bare .jsonl) unless
--labels is given. The default figure has train/val loss, LR, grad norm, throughput and GPU
memory; --diagnostics plots the per-layer metrics instead, one line per layer; --keys plots just
the named metrics, one panel each and one line per run.
"""

import argparse
import json
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")  # file output only, no display needed
import matplotlib.pyplot as plt  # noqa: E402

PANELS = [
    ("train_loss", "train loss"),
    ("val_loss", "val loss (periodic estimate)"),
    ("lr", "learning rate"),
    ("grad_norm", "grad norm (before clipping)"),
    ("tok_per_sec", "tokens / s"),
    ("max_mem_gb", "peak GPU memory (GB)"),
]
# Layers get the color cycle; the parameters outside the blocks get shades of gray.
OTHER_COLORS = defaultdict(lambda: "gray", token_embeddings="black", ln_final="darkgray", lm_head="dimgray")
DIAGNOSTICS = [
    "q_rms",
    "k_rms",
    "max_attn_logit",
    "attn_entropy",
    "resid_rms",
    "weight_norm",
    "update_norm",
    "gate_mean",
]


def load(path: str) -> dict[str, dict[int, float]]:
    """metric -> {step: value}. A resumed run can log a step twice; the later record wins."""
    metrics = defaultdict(dict)
    with open(path) as f:
        for line in f:
            record = json.loads(line)
            for key, value in record.items():
                if isinstance(value, (int, float)) and key != "step":
                    metrics[key][record["step"]] = value
    return metrics


def default_label(path: str) -> str:
    name = os.path.basename(path)
    return (
        os.path.basename(os.path.dirname(os.path.abspath(path))) if name == "log.jsonl" else name.removesuffix(".jsonl")
    )


def plot_curves(runs: dict[str, dict], ax_grid, panels=PANELS) -> None:
    for ax, (key, title) in zip(ax_grid.flat, panels):
        # Fixed color per run, so a run missing from one panel doesn't shift the others' colors.
        for run_index, (label, metrics) in enumerate(runs.items()):
            if key in metrics:
                steps = sorted(metrics[key])
                marker = "." if key == "val_loss" else None
                ax.plot(steps, [metrics[key][s] for s in steps], label=label, color=f"C{run_index}", marker=marker)
        ax.set_title(title)
        ax.set_xlabel("step")
    if panels[0][0] == "train_loss":
        ax_grid.flat[0].set_yscale("log")
    # The final full-validation loss is the number to compare runs by, so put it in the legend.
    for ax in ax_grid.flat[:2]:
        handles, labels = ax.get_legend_handles_labels()
        finals = [runs[label]["final_val_loss"] for label in labels]
        ax.legend(handles, [f"{lab} (final val {f[max(f)]:.3f})" if f else lab for lab, f in zip(labels, finals)])


def plot_diagnostics(runs: dict[str, dict], ax_grid) -> None:
    styles = ["-", "--", ":", "-."]
    for ax, name in zip(ax_grid.flat, DIAGNOSTICS):
        for run_index, (label, metrics) in enumerate(runs.items()):
            for key in sorted(k for k in metrics if k.endswith(f"/{name}")):
                steps = sorted(metrics[key])
                group = key.split("/")[0]
                ax.plot(
                    steps,
                    [metrics[key][s] for s in steps],
                    linestyle=styles[run_index % len(styles)],
                    color=f"C{int(m.group(1)) % 10}"
                    if (m := re.fullmatch(r"layer(\d+)", group))
                    else OTHER_COLORS[group],
                    label=f"{label} {group}" if len(runs) > 1 else group,
                )
        ax.set_title(name)
        ax.set_xlabel("step")
        if name == "update_norm":
            ax.set_yscale("log")
        ax.legend(fontsize="x-small")
    for ax in ax_grid.flat[len(DIAGNOSTICS) :]:
        ax.set_visible(False)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+", help="log.jsonl files, one per run")
    p.add_argument("--labels", nargs="+", help="legend labels, one per log (default: run directory names)")
    p.add_argument("--diagnostics", action="store_true", help="plot per-layer diagnostics instead of the curves")
    p.add_argument("--keys", nargs="+", help="plot just these metrics, one panel each (e.g. layer0/attn_entropy)")
    p.add_argument("-o", "--output", default="curves.png")
    args = p.parse_args()

    labels = args.labels or [default_label(path) for path in args.logs]
    runs = {label: load(path) for label, path in zip(labels, args.logs)}
    rows, cols = (1, len(args.keys)) if args.keys else (2, 4) if args.diagnostics else (2, 3)
    fig, ax_grid = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)
    if args.keys:
        plot_curves(runs, ax_grid, [(key, key) for key in args.keys])
    else:
        (plot_diagnostics if args.diagnostics else plot_curves)(runs, ax_grid)
    fig.tight_layout()
    fig.savefig(args.output, dpi=120)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
