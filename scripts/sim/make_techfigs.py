"""生成技术报告图：图2 roofline 预测 vs 实测、图3 延迟-成功率前沿（论文样式）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": ["Songti SC", "STSong", "Arial Unicode MS", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.5,
    "savefig.dpi": 300,
    "figure.dpi": 150,
})

OUT = "/Users/ranpin/projects/pi05-edge/docs/assets"

# ---------- 图 2：roofline 预测 vs 实测 ----------
phases = ["SigLIP\n(AI 266)", "Gemma 2B prefill\n(AI 998)", "expert step\n(AI 9)"]
roof = [22.7, 136.3, 5.7]
meas = [99.2, 213.6, 16.5]
x = np.arange(len(phases))
w = 0.34
fig, ax = plt.subplots(figsize=(3.6, 2.4))
b1 = ax.bar(x - w / 2, roof, w, label="roofline 下限", color="#b8c4d4", edgecolor="#5a6b80", linewidth=0.6)
b2 = ax.bar(x + w / 2, meas, w, label="实测", color="#4a78b5", edgecolor="#2f4d73", linewidth=0.6)
for rect, v in zip(b1, roof):
    ax.annotate(f"{v:.1f}", (rect.get_x() + rect.get_width() / 2, v), ha="center", va="bottom", fontsize=7)
for rect, v, r in zip(b2, meas, roof):
    ax.annotate(f"{v:.1f}\n({r/v:.0%} util)", (rect.get_x() + rect.get_width() / 2, v),
                ha="center", va="bottom", fontsize=7)
ax.set_xticks(x, phases)
ax.set_ylabel("耗时 (ms)")
ax.set_title("Orin, bf16, 单次推理", fontsize=9)
ax.legend(frameon=False, loc="upper left")
ax.set_ylim(0, 265)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_roofline.png")
plt.close(fig)

# ---------- 图 3：延迟-成功率前沿（全量 100 轮） ----------
arms = [
    ("BF16 · replan=5 / 10", 207, 99 / 100, "o", "#4a78b5"),
    ("cache=2 (BF16)", 157, 78 / 100, "s", "#c47f2a"),
    ("全 INT8", 147, 72 / 100, "^", "#9b3f3f"),
    ("视觉池化 pool=2", 135, 72 / 100, "P", "#7b5aa6"),
    ("pool=2 + replan=10", 137, 77 / 100, "X", "#7b5aa6"),
]
fig, ax = plt.subplots(figsize=(3.8, 3.1))
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - h) / d, 100 * (c + h) / d
for name, ms, acc, mk, c in arms:
    k = acc * 100
    ax.scatter(ms, k, marker=mk, s=46, color=c, zorder=3, label=name)
    lo, hi = wilson(k, 100)
    yerr = [[max(0.0, k - lo)], [max(0.0, hi - k)]]
    ax.errorbar(ms, k, yerr=yerr, fmt="none", ecolor=c, elinewidth=0.8, capsize=2, alpha=0.7, zorder=2)
ax.axhline(98.8, color="#888", lw=0.6, ls=":")
ax.set_xlabel("server L1 延迟 (ms)")
ax.set_ylabel("成功率 (%)")
ax.set_xlim(118, 232)
ax.set_ylim(60, 106)
ax.set_title("libero_spatial · seed 7 · n=100/臂", fontsize=9)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=6.8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_frontier.png")
plt.close(fig)
print("figs done")
