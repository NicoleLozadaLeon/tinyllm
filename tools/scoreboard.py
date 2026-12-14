"""Scoreboard S1-S7 (section 6.3): joins the PyTorch CSV of bench_torch.py with ours
(results/scoreboard_ours.csv, written by our benchmarks with --scenario) by scenario and case.
Our column is the best of our implementations; ratio = Torch-GPU / ours for times and
ours / Torch-GPU for tokens/s (above 1 = we are faster).

  python tools/scoreboard.py results/torch_gpu.csv results/scoreboard_ours.csv > report/scoreboard.md
"""
import sys

import pandas as pd

torch_df = pd.read_csv(sys.argv[1])
ours = pd.read_csv(sys.argv[2])


def fmt(value):
    return "-" if value is None else f"{value:.4g}"


lines = ["| Scenario | Case | Ours (best impl) | Torch-GPU | Torch-compiled | Torch-GPU / ours |",
         "|---|---|---|---|---|---|"]
for (scenario, case), group in torch_df.groupby(["scenario", "case"], sort=False):
    unit = group["unit"].iloc[0]
    higher_is_better = unit == "tokens/s"
    eager = group[group["mode"] == "eager"]["median"]
    compiled = group[group["mode"] == "compiled"]["median"]
    torch_value = float(eager.iloc[0]) if len(eager) else float(group["median"].iloc[0])   # S6 has mode "cpu"
    compiled_value = float(compiled.iloc[0]) if len(compiled) else None

    if scenario == "S6":   # the HF case has another label: compare with our 768-merge rows
        mine = ours[ours["scenario"] == "S6"]
    else:
        mine = ours[(ours["scenario"] == scenario) & (ours["case"] == case)]
    if mine.empty:
        lines.append(f"| {scenario} | {case} | - | {fmt(torch_value)} | {fmt(compiled_value)} | - |")
        continue
    row = mine.loc[mine["median"].idxmax() if higher_is_better else mine["median"].idxmin()]
    ratio = row["median"] / torch_value if higher_is_better else torch_value / row["median"]
    lines.append(f"| {scenario} | {case} | {row['median']:.4g} {unit} ({row['mode']}) | {fmt(torch_value)} | "
                 f"{fmt(compiled_value)} | {ratio:.2f}x |")
print("\n".join(lines))
