"""Generate publication-grade vector figures for the FMA-Exact preprint."""
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STYLE = ROOT / "paper" / "paper.mplstyle"
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use(str(STYLE))

# Petroff 6 palette
BLUE = "#5790fc"
ORANGE = "#f89c20"
RED = "#e42536"
PURPLE = "#964a8b"
GRAY = "#9c9ca1"
VIOLET = "#7a21dd"
DARK = "#1f2328"

p1 = json.loads((ROOT / "results" / "phase1_summary.json").read_text(encoding="utf-8"))
p2 = json.loads((ROOT / "results" / "phase2_summary.json").read_text(encoding="utf-8"))
gpu = json.loads((ROOT / "results" / "gpu_microbench.json").read_text(encoding="utf-8"))
sol_ref = json.loads((ROOT / "benchmarks" / "reference" / "sollya_device_bf16.json").read_text(encoding="utf-8"))["families"]

suite_a = [r for r in p1["rows"] if r["suite"] == "A"]
suite_b = [r for r in p1["rows"] if r["suite"] == "B"]
suite_c = [r for r in p1["rows"] if r["suite"] == "C"]


def fig1_sollya_blowup():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 2.85))
    fig.set_constrained_layout_pads(w_pad=0.14)

    # Panel (a): Real-arithmetic Sollya vs Native BF16-FMA blow-up across 5 representative families (including 154x gelu_fwd)
    fams = [
        ("gelu_fwd", "gelu fwd", "v", VIOLET),
        ("sigmoid_fwd", "sigmoid fwd", "o", BLUE),
        ("tanh_fwd", "tanh fwd", "s", ORANGE),
        ("sigmoid_bwd", "sigmoid bwd", "^", PURPLE),
        ("tanh_bwd", "tanh bwd", "D", RED),
    ]
    degs = [3, 4, 5, 6]
    ratios_by_fam = {}
    for fam, label, mk, col in fams:
        ratios = []
        for d in degs:
            row = next(r for r in suite_a if r["name"] == fam and r["degree"] == d)
            real_sol = sol_ref[fam][f"D{d}"]["sollya_max_error"]
            dev_sol = float(row["baselines"]["sollya"]["error"])
            ratios.append(dev_sol / real_sol)
        ratios_by_fam[fam] = ratios
        ax1.plot(degs, ratios, marker=mk, color=col, label=label, linewidth=1.55, markersize=4.8)

    ax1.axhline(1.0, color=GRAY, linestyle="--", linewidth=0.9)
    ax1.set_yscale("log")
    ax1.set_ylim(0.8, 280)
    ax1.set_xticks(degs)
    ax1.set_xticklabels([f"D{d}" for d in degs])
    ax1.set_ylabel("Native BF16 / Real-arith error ratio")
    ax1.set_xlabel("Polynomial degree")
    ax1.set_title("(a) Sollya blow-up in BF16 FMA", fontsize=9.5)
    gelu_d6 = ratios_by_fam["gelu_fwd"][-1]
    sig_d6 = ratios_by_fam["sigmoid_fwd"][-1]
    ax1.annotate(f"{gelu_d6:.1f}\u00d7", xy=(6, gelu_d6), xytext=(4.85, 138.0),
                 fontsize=7.8, fontweight="bold", color=VIOLET,
                 arrowprops=dict(arrowstyle="->", color=VIOLET, lw=0.8))
    ax1.annotate(f"{sig_d6:.1f}\u00d7", xy=(6, sig_d6), xytext=(4.85, 52.0),
                 fontsize=7.5, fontweight="bold", color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.8))
    ax1.legend(loc="upper left", fontsize=7.0, ncol=1)

    # Panel (b): Median native BF16 error across all 8 families
    med_paper, med_sol, med_ours = [], [], []
    for d in degs:
        rs = [r for r in suite_a if r["degree"] == d]
        med_paper.append(statistics.median(float(r["baselines"]["current"]["error"]) for r in rs) * 1e3)
        med_sol.append(statistics.median(float(r["baselines"]["sollya"]["error"]) for r in rs) * 1e3)
        med_ours.append(statistics.median(float(r["winner"]["error"]) for r in rs) * 1e3)

    x = np.arange(len(degs))
    w = 0.26
    ax2.bar(x - w, med_paper, width=w, color=GRAY, label="arXiv:2610.00049", edgecolor=DARK, linewidth=0.4)
    ax2.bar(x, med_sol, width=w, color=ORANGE, label="Sollya fpminimax", edgecolor=DARK, linewidth=0.4, hatch="//")
    ax2.bar(x + w, med_ours, width=w, color=BLUE, label="FMA-Exact (ours)", edgecolor=DARK, linewidth=0.4)
    for xi, val in zip(x + w, med_ours):
        ax2.text(xi + 0.03, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=7, fontweight="bold", color=BLUE)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"D{d}" for d in degs])
    ax2.set_ylabel(r"Median max abs error ($\times 10^{-3}$)")
    ax2.set_xlabel("Polynomial degree (8 families)")
    ax2.set_ylim(0, 35.5)
    ax2.set_title("(b) Suite A median native BF16 error", fontsize=9.5)
    ax2.legend(loc="upper left", fontsize=7.4)

    fig.savefig(FIG_DIR / "fig1_sollya_blowup.pdf")
    fig.savefig(FIG_DIR / "fig1_sollya_blowup.png", dpi=300)
    plt.close(fig)


def fig2_sigmoid_cliff():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 2.75))
    fig.set_constrained_layout_pads(w_pad=0.14)

    # Read ALL values dynamically from JSON (zero hardcoded errors/decreases!)
    row_free = next(r for r in suite_a if r["name"] == "sigmoid_fwd" and r["degree"] == 3)
    row_mono = next(r for r in suite_b if r["monotone"] and r["split"] is None)
    row_fixed = next(r for r in suite_b if r["monotone"] and r["split"] == 2.25)
    p2_sig = p2["sigmoid"]
    v_mono = float(row_mono["winner"]["error"])
    v_fixed = float(row_fixed["winner"]["error"])
    v_signed = float(p2_sig["signed_cubic"]["winner"]["error"])
    v_offset = float(p2_sig["free_offset"]["winner"]["error"])
    v_base = float(row_free["baselines"]["current"]["error"])
    d_base = int(row_free["baselines"]["current"]["decreases"])
    v_free = float(row_free["winner"]["error"])
    d_free = int(row_free["winner"]["decreases"])

    labels = [
        "Single-piece\nmonotone (0 decr.)",
        "Fixed-0.5 split\nmonotone (0 decr.)",
        "Signed cubics\nmonotone (0 decr.)",
        "Free-offset lop3\nmonotone (ours)",
        f"Paper / Sollya\n({d_base} decr.)",
        f"Unconstrained\nglobal opt ({d_free})",
    ]
    vals = [v_mono, v_fixed, v_signed, v_offset, v_base, v_free]
    colors = [RED, ORANGE, PURPLE, BLUE, GRAY, VIOLET]
    y = np.arange(len(labels))
    bars = ax1.barh(y, vals, color=colors, edgecolor=DARK, linewidth=0.45, height=0.62)
    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.3)
    ax1.invert_yaxis()
    ax1.set_xlim(0.004, 0.45)
    ax1.set_xlabel("Max absolute error on [-6, 6] (log scale)")
    ax1.set_title("(a) 3-FMA BF16 sigmoid monotonicity", fontsize=9.5)
    ax1.grid(True, axis="x", color="#e5e7eb", linewidth=0.6)
    ax1.grid(False, axis="y")
    for bar, v in zip(bars, vals):
        tag = f"{v:.4f}" if v < 0.02 else f"{v:.3f}"
        ax1.text(v * 1.12, bar.get_y() + bar.get_height() / 2, tag,
                 va="center", ha="left", fontsize=7.2,
                 fontweight="bold" if v == v_offset else "normal",
                 color=BLUE if v == v_offset else DARK)

    # Panel (b): Eight measured fixed splits + highlight BOTH tied optimal splits (2.25 and 2.5)
    splits_data = p2_sig["fixed_split_proofs"]
    xs = [r["split"] for r in splits_data]
    ys = [float(r["winner"]["error"]) * 1e3 for r in splits_data]
    ax2.plot(xs, ys, marker="o", color=BLUE, linewidth=1.7, markersize=5, label="Free-offset lop3 (0 decr.)")
    ax2.axhline(v_base * 1e3, color=GRAY, linestyle="--", linewidth=1.0, label=f"Paper/Sollya ({d_base} decr.)")
    ax2.axhline(v_free * 1e3, color=VIOLET, linestyle=":", linewidth=1.1, label=f"Unconstrained opt ({d_free} decr.)")
    opt_splits = [r["split"] for r in splits_data if abs(float(r["winner"]["error"]) - v_offset) < 1e-12]
    ax2.scatter(opt_splits, [v_offset * 1e3] * len(opt_splits), color=RED, zorder=5, s=42)
    drop_pct = (1.0 - v_offset / v_mono) * 100.0
    ax2.annotate(f"Global opt (s=2.25, 2.5):\n{v_offset*1e3:.2f}e-3 (-{drop_pct:.2f}%)",
                 xy=(2.25, v_offset * 1e3), xytext=(1.55, 40.0),
                 fontsize=7.2, fontweight="bold", color=RED,
                 arrowprops=dict(arrowstyle="->", color=RED, lw=0.8))
    ax2.set_xlabel("Measured magnitude split s")
    ax2.set_ylabel(r"Max absolute error ($\times 10^{-3}$)")
    ax2.set_ylim(0, 82)
    ax2.set_title("(b) Measured splits (16,576 certified)", fontsize=9.5)
    ax2.legend(loc="upper left", fontsize=7.0)

    fig.savefig(FIG_DIR / "fig2_sigmoid_cliff.pdf")
    fig.savefig(FIG_DIR / "fig2_sigmoid_cliff.png", dpi=300)
    plt.close(fig)


def fig3_schedules_certs():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 2.95))
    fig.set_constrained_layout_pads(w_pad=0.14)

    # Panel (a): ALL 12 globally certified Horner vs Estrin pairs (including FP16 rsqrt D2!)
    pairs = [
        ("exp2", "bf16", 3, "exp2 BF16 D3"),
        ("exp2", "fp16", 3, "exp2 FP16 D3"),
        ("exp2", "fp16", 4, "exp2 FP16 D4"),
        ("exp2", "e4m3", 3, "exp2 E4M3 D3"),
        ("rsqrt", "bf16", 2, "rsqrt BF16 D2"),
        ("rsqrt", "bf16", 3, "rsqrt BF16 D3"),
        ("rsqrt", "fp16", 2, "rsqrt FP16 D2"),
        ("rsqrt", "fp16", 3, "rsqrt FP16 D3"),
        ("cos", "bf16", 3, "cos BF16 D3"),
        ("cos", "bf16", 4, "cos BF16 D4"),
        ("sin", "bf16", 3, "sin BF16 D3"),
        ("sin", "bf16", 4, "sin BF16 D4"),
    ]
    labels, ratios, cols = [], [], []
    for name, fmt, deg, lbl in pairs:
        rh = next(r for r in suite_c if (r["name"], r["format"], r["degree"], r["tree"]) == (name, fmt, deg, "horner"))
        re_ = next(r for r in suite_c if (r["name"], r["format"], r["degree"], r["tree"]) == (name, fmt, deg, "estrin"))
        ratio = float(re_["winner"]["error"]) / float(rh["winner"]["error"])
        labels.append(lbl)
        ratios.append(ratio)
        cols.append(BLUE if ratio < 1.0 else ORANGE)

    y = np.arange(len(labels))
    ax1.barh(y, ratios, color=cols, edgecolor=DARK, linewidth=0.4, height=0.66)
    ax1.axvline(1.0, color=DARK, linestyle="--", linewidth=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=6.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0.7, 1.64)
    ax1.set_xlabel("Estrin / Horner optimal error (< 1: Estrin wins)")
    ax1.set_title("(a) All 12 Horner vs Estrin pairs", fontsize=9.5)
    ax1.grid(True, axis="x", color="#e5e7eb", linewidth=0.6)
    ax1.grid(False, axis="y")
    for yi, r in zip(y, ratios):
        if r < 0.96:
            ax1.text(r - 0.015, yi, f"{r:.2f}\u00d7", va="center", ha="right", fontsize=6.7,
                     fontweight="bold", color="white")
        else:
            ax1.text(max(r, 1.0) + 0.018, yi, f"{r:.2f}\u00d7", va="center", ha="left", fontsize=6.7,
                     fontweight="bold" if r < 1.0 else "normal",
                     color=BLUE if r < 1.0 else DARK)

    # Panel (b): Level-3 .cert replay time vs leaf count with clean non-overlapping labels
    certs = p2["certification"]["certificates"]
    leaves = [c["leaves"] for c in certs]
    secs = [c["seconds"] for c in certs]
    c_cols = [RED if c["conflicts"] > 0 else BLUE for c in certs]
    ax2.scatter(leaves, secs, c=c_cols, s=26, edgecolors=DARK, linewidths=0.4, zorder=4)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(40, 1.2e7)
    ax2.set_ylim(1e-3, 120)
    ax2.set_xlabel("Proof-tree leaves (log scale)")
    ax2.set_ylabel("Independent replay time (s)")
    ax2.set_title("(b) Level-3 .cert replay (18/18 passed)", fontsize=9.5)
    ann = {
        "sigmoid_fwd_bf16_d3_offset.cert": ("sigmoid lop3", (1.2e4, 8.0)),
        "tanh_fwd_bf16_d4_horner.cert": ("tanh D4", (2.5e5, 0.55)),
        "exp2_fp16_d3_horner.cert": ("exp2 FP16 D3", (8.0e3, 0.025)),
        "sigmoid_fwd_bf16_d3_horner_mono.cert": ("sigmoid mono", (1.5e4, 48.0)),
    }
    for c in certs:
        if c["file"] in ann:
            txt, pos_xy = ann[c["file"]]
            ax2.annotate(txt, xy=(c["leaves"], c["seconds"]), xytext=pos_xy,
                         fontsize=6.8, color=DARK,
                         arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7))
    ax2.scatter([], [], c=BLUE, s=24, edgecolors=DARK, linewidths=0.4, label="Forward-only cert")
    ax2.scatter([], [], c=RED, s=24, edgecolors=DARK, linewidths=0.4, label="With mono conflicts")
    ax2.legend(loc="lower right", fontsize=7.0)

    fig.savefig(FIG_DIR / "fig3_schedules_certs.pdf")
    fig.savefig(FIG_DIR / "fig3_schedules_certs.png", dpi=300)
    plt.close(fig)


def fig4_rtx5070_bench():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.7, 2.95), sharey=True)
    fig.set_constrained_layout_pads(w_pad=0.10)
    bms = gpu["benchmarks"]
    short = [
        "sigmoid D3 (free)",
        "exp2 BF16 D2",
        "exp2 BF16 D3",
        "exp2 FP16 D3",
        "sigmoid D3 lop3",
        "sigmoid lop3+clamp",
        "sin D4 Estrin (5 FMA)",
        "tanh D4 (+cap)",
    ]
    order = [
        "sigmoid_bf16_d3",
        "exp2_bf16_d2",
        "exp2_bf16_d3",
        "exp2_fp16_d3",
        "sigmoid_bf16_d3_offset",
        "sigmoid_bf16_d3_offset_clamped",
        "sin_bf16_d4_estrin",
        "tanh_bf16_d4",
    ]
    by_k = {b["kernel"]: b for b in bms}
    sp_reg = [by_k[k]["regimes"]["register_64x"]["speedup"] for k in order]
    sp_l2 = [by_k[k]["regimes"]["l2_stream_4m"]["speedup"] for k in order]

    y = np.arange(len(order))
    h = 0.36
    b1 = ax1.barh(y - h / 2, sp_reg, height=h, color=BLUE, edgecolor=DARK, linewidth=0.4, label="Register 64\u00d7 loop")
    ax1.barh(y + h / 2, sp_l2, height=h, color=GRAY, edgecolor=DARK, linewidth=0.4, label="Single-pass 4M")
    ax1.axvline(1.0, color=DARK, linestyle="--", linewidth=0.85)
    max_sp = max(sp_reg)
    for bar, v in zip(b1, sp_reg):
        ax1.text(v + 0.08, bar.get_y() + bar.get_height() / 2, f"{v:.2f}\u00d7", va="center", ha="left",
                 fontsize=6.9, fontweight="bold", color=BLUE)
    ax1.set_yticks(y)
    ax1.set_yticklabels(short, fontsize=7.3)
    ax1.invert_yaxis()
    ax1.set_xlabel("Speedup vs FP32 SFU (packed I/O)")
    ax1.set_xlim(0, max_sp * 1.24)
    ax1.grid(True, axis="x", color="#e5e7eb", linewidth=0.6)
    ax1.grid(False, axis="y")
    ax1.set_title("(a) RTX 5070 (sm_120) speedup", fontsize=9.5)
    ax1.legend(loc="lower right", fontsize=6.9)

    poly_g = [by_k[k]["regimes"]["register_64x"]["poly_gelem_s"] / 1000.0 for k in order]
    sfu_g = [by_k[k]["regimes"]["register_64x"]["sfu_gelem_s"] / 1000.0 for k in order]
    b3 = ax2.barh(y - h / 2, poly_g, height=h, color=BLUE, edgecolor=DARK, linewidth=0.4, label="FMA-Exact PTX")
    ax2.barh(y + h / 2, sfu_g, height=h, color=ORANGE, edgecolor=DARK, linewidth=0.4, hatch="//", label="FP32 SFU PTX")
    max_g = max(max(poly_g), max(sfu_g))
    for bar, v in zip(b3, poly_g):
        ax2.text(v + 0.08, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", ha="left",
                 fontsize=6.8, fontweight="bold", color=BLUE)
    ax2.set_xlabel("Register-resident throughput (Telem / s)")
    ax2.set_xlim(0, max_g * 1.24)
    ax2.grid(True, axis="x", color="#e5e7eb", linewidth=0.6)
    ax2.grid(False, axis="y")
    ax2.set_title("(b) In-domain compute throughput", fontsize=9.5)
    ax2.legend(loc="lower right", fontsize=6.9)

    fig.savefig(FIG_DIR / "fig4_rtx5070_bench.pdf")
    fig.savefig(FIG_DIR / "fig4_rtx5070_bench.png", dpi=300)
    plt.close(fig)


def fig5_b200_packed_sfu():
    b200_path = ROOT / "results" / "b200_benchmarks.json"
    if not b200_path.exists():
        return
    b200 = json.loads(b200_path.read_text(encoding="utf-8"))
    bms = {r["kernel"]: r for r in b200["part2_ptx"]["microbench"]}
    acc = {r["kernel"]: r for r in b200["part2_ptx"]["accuracy"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.15), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.set_constrained_layout_pads(w_pad=0.14)

    order = [
        ("exp2_bf16_d2", "exp2 BF16 D2\n(2 FMAs)"),
        ("sigmoid_bf16_d3", "sigmoid BF16 D3\n(3 FMAs, free)"),
        ("exp2_fp16_d3", "exp2 FP16 D3\n(3 FMAs)"),
        ("exp2_bf16_d3", "exp2 BF16 D3\n(3 FMAs)"),
        ("swish_bf16_d3", "swish BF16 D3\n(4 FMAs)"),
        ("tanh_bf16_d4", "tanh BF16 D4\n(4 FMAs + cap)"),
        ("sigmoid_bf16_d3_offset_setge", "sigmoid D3 lop3\n(0 decr., set.ge)"),
    ]
    y = np.arange(len(order))
    h = 0.27
    poly_t = [bms[k]["reg_64x"]["poly_telem_s"] for k, _ in order]
    psfu_t = [bms[k]["reg_64x"]["packed_sfu_telem_s"] for k, _ in order]
    sfu_t = [bms[k]["reg_64x"]["fp32_sfu_telem_s"] for k, _ in order]
    sp_psfu = [bms[k]["reg_64x"]["speedup_vs_packed_sfu"] for k, _ in order]

    b1 = ax1.barh(y - h, poly_t, height=h, color=BLUE, edgecolor=DARK, linewidth=0.4, label="FMA-Exact PTX")
    ax1.barh(y, psfu_t, height=h, color=ORANGE, edgecolor=DARK, linewidth=0.4, hatch="//", label="Packed HW SFU (bf16x2/f16x2)")
    ax1.barh(y + h, sfu_t, height=h, color=GRAY, edgecolor=DARK, linewidth=0.4, label="FP32 scalar SFU")

    for bar, v, sp in zip(b1, poly_t, sp_psfu):
        col = BLUE if sp >= 1.0 else RED
        ax1.text(v + 0.22, bar.get_y() + bar.get_height() / 2, f"{v:.1f} T/s ({sp:.2f}\u00d7)",
                 va="center", ha="left", fontsize=6.5, fontweight="bold", color=col)

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in order], fontsize=6.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 21.8)
    ax1.set_xlabel("Register-resident throughput (Tera-elements / s)")
    ax1.set_title("(a) NVIDIA B200 (sm_100): vs Packed HW SFU", fontsize=9.0)
    ax1.grid(True, axis="x", color="#e5e7eb", linewidth=0.6)
    ax1.grid(False, axis="y")
    ax1.legend(loc="lower right", fontsize=6.3)

    # Panel (b): exp2 hardware accuracy ratio vs packed hardware ex2.approx (lower is better!)
    exp_items = [
        ("BF16 exp2 D2\n(3.43\u00d7 faster)", acc["exp2_bf16_d2"]["max_abs_err"] / acc["psfu_exp2_bf16"]["max_abs_err"], acc["exp2_bf16_d2"]["max_abs_err"], acc["psfu_exp2_bf16"]["max_abs_err"]),
        ("BF16 exp2 D3\n(2.35\u00d7 faster)", acc["exp2_bf16_d3"]["max_abs_err"] / acc["psfu_exp2_bf16"]["max_abs_err"], acc["exp2_bf16_d3"]["max_abs_err"], acc["psfu_exp2_bf16"]["max_abs_err"]),
        ("FP16 exp2 D3\n(2.36\u00d7 faster)", acc["exp2_fp16_d3"]["max_abs_err"] / acc["psfu_exp2_fp16"]["max_abs_err"], acc["exp2_fp16_d3"]["max_abs_err"], acc["psfu_exp2_fp16"]["max_abs_err"]),
    ]
    x2 = np.arange(len(exp_items))
    w2 = 0.34
    ax2.bar(x2 - w2 / 2, [1.0] * len(exp_items), width=w2, color=ORANGE, edgecolor=DARK, linewidth=0.4, hatch="//", label="HW ex2.approx (1.00\u00d7)")
    bars2 = ax2.bar(x2 + w2 / 2, [it[1] for it in exp_items], width=w2, color=BLUE, edgecolor=DARK, linewidth=0.4, label="FMA-Exact (0 decr.)")
    ax2.axhline(1.0, color=DARK, linestyle="--", linewidth=0.8)
    for bar, it in zip(bars2, exp_items):
        drop = (1.0 - it[1]) * 100.0
        ax2.text(bar.get_x() + bar.get_width() / 2 + 0.04, it[1] + 0.025, f"-{drop:.1f}%",
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=BLUE)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([it[0] for it in exp_items], fontsize=6.6)
    ax2.set_ylim(0, 1.34)
    ax2.set_ylabel("Max abs error / HW ex2.approx")
    ax2.set_title("(b) B200 exp2: lower error & faster", fontsize=9.0)
    ax2.grid(True, axis="y", color="#e5e7eb", linewidth=0.6)
    ax2.grid(False, axis="x")
    ax2.legend(loc="upper center", ncol=1, fontsize=6.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e5e7eb")

    fig.savefig(FIG_DIR / "fig5_b200_packed_sfu.pdf")
    fig.savefig(FIG_DIR / "fig5_b200_packed_sfu.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig1_sollya_blowup()
    fig2_sigmoid_cliff()
    fig3_schedules_certs()
    fig4_rtx5070_bench()
    fig5_b200_packed_sfu()
    print("Generated figures in", FIG_DIR)
