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

# ---------- 图 3：延迟-成功率前沿 ----------
# (name, L1 ms, success, n, marker, color)
arms = [
    ("BF16 · replan=5（保活/连续）", 207.5, 20 / 20, "o", "#2f6f4f"),
    ("BF16 · replan=5（含集间静默）", 274, 20 / 20, "o", "#4a78b5"),
    ("BF16 · replan=10", 282, 20 / 20, "D", "#4a78b5"),
    ("cache=2 (BF16)", 202, 15 / 20, "s", "#c47f2a"),
    ("全 INT8", 207, 15 / 20, "^", "#9b3f3f"),
    ("仅 encoder INT8", 224, 13 / 20, "v", "#9b3f3f"),
    ("BF16 + vision pool=2", 138.7, 16 / 20, "P", "#7b5aa6"),
]
fig, ax = plt.subplots(figsize=(3.6, 3.1))
for name, ms, acc, mk, c in arms:
    ax.scatter(ms, acc * 100, marker=mk, s=42, color=c, zorder=3, label=name)
# Wilson 95% CI 误差棒（n=20）
def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * (c - h) / d, 100 * (c + h) / d
for name, ms, acc, mk, c in arms:
    lo, hi = wilson(acc * 20, 20)
    yerr = [[max(0.0, acc * 100 - lo)], [max(0.0, hi - acc * 100)]]
    ax.errorbar(ms, acc * 100, yerr=yerr,
                fmt="none", ecolor=c, elinewidth=0.8, capsize=2, alpha=0.7, zorder=2)
ax.axhline(100, color="#888", lw=0.6, ls=":")
ax.set_xlabel("server L1 延迟 (ms)")
ax.set_ylabel("成功率 (%)")
ax.set_xlim(125, 305)
ax.set_ylim(50, 108)
ax.set_title("libero_spatial · seed 7 · n=10/task", fontsize=9)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=7)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_frontier.png")
plt.close(fig)
print("figs done")
