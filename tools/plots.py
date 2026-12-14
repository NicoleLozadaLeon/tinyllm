"""One figure per (benchmark, case, unit) from the bench_*.csv files, log-log, with the median and
the min-max range; plus summary.csv with the exact numbers for the tables of the report.

  python tools/plots.py report/figures results/bench_*.csv
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
df = pd.concat([pd.read_csv(p) for p in sys.argv[2:]], ignore_index=True)
keys = ["bench", "case", "unit", "impl", "scope", "threads", "size"]
summary = df.groupby(keys)["value"].agg(["median", "min", "max", "count"]).reset_index()
summary.to_csv(out / "summary.csv", index=False)
print(f"{len(summary)} rows -> {out / 'summary.csv'}")

for (bench, case, unit), part in summary.groupby(["bench", "case", "unit"]):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for (impl, scope, threads), line in part.groupby(["impl", "scope", "threads"]):
        line = line.sort_values("size")
        label = f"{impl} ({scope})" + (f" {threads} thr" if impl == "cpu-mt" else "")
        ax.errorbar(line["size"], line["median"],
                    yerr=[line["median"] - line["min"], line["max"] - line["median"]],
                    marker="o", capsize=3, label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    xlabel = {"server": "clients", "bpe-train": "merges", "bpe-encode": "merges", "sample": "batch (rows)",
              "attention-decode": "context (tokens)"}.get(bench, "size (tokens / rows)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(unit)
    ax.set_title(f"{bench}: {case}", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    name = f"{bench}_{case}_{unit}".replace(" ", "_").replace("/", "per")
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)
print(f"figures -> {out}")
