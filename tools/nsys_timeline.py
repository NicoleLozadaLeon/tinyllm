"""Timeline of an nsys profile as a PNG (section 6.6: "the timeline of one request and of a batch of 16,
and the share of time in copies, kernels and idle gaps"), without opening the Nsight Systems GUI.

Reads the SQLite export of the profile and draws four rows on a common time axis:
  NVTX      the ranges tokenize / prefill / decode / sample (CPU thread of the scheduler)
  CUDA API  cudaLaunchKernel, cudaMemcpy, ... (CPU)
  kernels   every kernel on the GPU, colored by name
  copies    memcpy / memset on the GPU
Two panels: the whole request window, and a zoom on --zoom-ms milliseconds of decode.
It also prints the share of the window that the GPU spends in kernels, in copies, and idle.

  nsys export --type sqlite --force-overwrite true -o one_request.sqlite one_request.nsys-rep
  python tools/nsys_timeline.py one_request.sqlite report/figures/nsys_one_request.png --title "1 request"
"""
import argparse
import sqlite3

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUR_RANGES = {"tokenize", "prefill", "decode", "sample"}   # the NVTX ranges of our server
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def tables(con):
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def columns(con, table):
    return {r[1] for r in con.execute(f"PRAGMA table_info({table})")}


def strings(con):
    if "StringIds" not in tables(con):
        return {}
    return dict(con.execute("SELECT id, value FROM StringIds"))


def short(name):
    """tinyllm::gpu::<unnamed>::gemmKernel(const float*, ...) -> gemmKernel"""
    name = name.split("(")[0]
    return name.split("::")[-1]


def load(path):
    con = sqlite3.connect(path)
    names = strings(con)
    have = tables(con)
    out = {"nvtx": [], "api": [], "kernel": [], "copy": []}

    if "NVTX_EVENTS" in have:
        cols = columns(con, "NVTX_EVENTS")
        text_id = "textId" if "textId" in cols else "NULL"
        for start, end, text, tid in con.execute(f"SELECT start, end, text, {text_id} FROM NVTX_EVENTS WHERE end IS NOT NULL"):
            label = text if text else names.get(tid, "")
            if label:
                out["nvtx"].append((start, end, label))
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in have:
        for start, end, nid in con.execute("SELECT start, end, nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"):
            out["api"].append((start, end, names.get(nid, "api").split("_v")[0]))
    if "CUPTI_ACTIVITY_KIND_KERNEL" in have:
        cols = columns(con, "CUPTI_ACTIVITY_KIND_KERNEL")
        key = "shortName" if "shortName" in cols else "demangledName"
        for start, end, nid in con.execute(f"SELECT start, end, {key} FROM CUPTI_ACTIVITY_KIND_KERNEL"):
            out["kernel"].append((start, end, short(names.get(nid, "kernel"))))
    for table, label in [("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")]:
        if table in have:
            for start, end in con.execute(f"SELECT start, end FROM {table}"):
                out["copy"].append((start, end, label))
    con.close()
    return out


def union_length(intervals, lo, hi):
    """total length of the union of [start, end) clipped to [lo, hi)"""
    spans = sorted((max(s, lo), min(e, hi)) for s, e, _ in intervals if e > lo and s < hi)
    total, cur_s, cur_e = 0, None, None
    for s, e in spans:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def draw(ax, data, lo, hi, color_of, title):
    rows = [("NVTX (CPU)", "nvtx"), ("CUDA API (CPU)", "api"), ("kernels (GPU)", "kernel"), ("copias (GPU)", "copy")]
    for y, (_, key) in enumerate(rows):
        for s, e, name in data[key]:
            if e < lo or s > hi:
                continue
            color = color_of(name) if key in ("kernel", "nvtx") else ("#9c9c9c" if key == "api" else "#ec4647")
            ax.barh(y, (e - s) / 1e6, left=(s - lo) / 1e6, height=0.6, color=color, linewidth=0)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, (hi - lo) / 1e6)
    ax.set_xlabel("ms")
    ax.set_title(title, fontsize=9)
    ax.grid(axis="x", alpha=0.25)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sqlite")
    p.add_argument("png")
    p.add_argument("--title", default="")
    p.add_argument("--zoom-ms", type=float, default=2.0, help="length of the zoomed panel")
    p.add_argument("--span", choices=["auto", "kernels"], default="auto",
                   help="auto: our NVTX ranges if any, else the kernel span; kernels: always the kernel span")
    a = p.parse_args()

    data = load(a.sqlite)
    # the window: from the first to the last of OUR NVTX ranges. PyTorch emits NVTX ranges of its own
    # while it starts (none of these names), so for a PyTorch profile the window is the kernel span.
    ours = [r for r in data["nvtx"] if r[2] in OUR_RANGES]
    if ours and a.span != "kernels":
        lo = min(s for s, _, _ in ours)
        hi = max(e for _, e, _ in ours)
    elif data["kernel"]:
        lo = min(s for s, _, _ in data["kernel"])
        hi = max(e for _, e, _ in data["kernel"])
    else:
        raise SystemExit("no NVTX ranges of ours and no kernels in the profile")
    by_nvtx = bool(ours) and a.span != "kernels"
    window = hi - lo
    kern = union_length(data["kernel"], lo, hi)
    copy = union_length(data["copy"], lo, hi)
    busy = union_length(data["kernel"] + data["copy"], lo, hi)
    launches = sum(1 for s, e, n in data["api"] if lo <= s <= hi and "Launch" in n)
    print(f"{a.title}: window {window / 1e6:.2f} ms ({'first to last NVTX range of ours' if by_nvtx else 'first to last kernel'})")
    print(f"  GPU in kernels {kern / window:6.1%}  in copies {copy / window:6.1%}  idle {1 - busy / window:6.1%}")
    print(f"  kernel launches in the window: {launches}")

    # one color per name, the most frequent first, the rest gray
    counts = {}
    for _, _, n in data["kernel"] + data["nvtx"]:
        counts[n] = counts.get(n, 0) + 1
    top = [n for n, _ in sorted(counts.items(), key=lambda kv: -kv[1])][: len(COLORS)]
    color_of = lambda n: COLORS[top.index(n)] if n in top else "#c8c8c8"  # noqa: E731

    decode = [r for r in data["nvtx"] if r[2] == "decode"]
    # no decode ranges (PyTorch): start at the kernel a quarter of the way in; in bench_torch S1 (decode) runs
    # first and has most of the kernels, so that lands in decode
    kernels = sorted(data["kernel"])
    zlo = decode[len(decode) // 2][0] if decode else kernels[len(kernels) // 4][0]
    zhi = min(hi, zlo + int(a.zoom_ms * 1e6))

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 5.6))
    draw(a1, data, lo, hi, color_of, f"{a.title}: toda la ventana ({window / 1e6:.1f} ms)")
    draw(a2, data, zlo, zhi, color_of, f"zoom de {a.zoom_ms:g} ms en decode")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[i]) for i in range(len(top))]
    fig.legend(handles, top, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(a.png, dpi=160)
    print(f"  -> {a.png}")


if __name__ == "__main__":
    main()
