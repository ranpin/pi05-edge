import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": ["Songti SC", "Arial Unicode MS", "DejaVu Sans"], "font.size": 9})
OUT = "/Users/ranpin/projects/pi05-edge/docs/assets"

nodes = [
    ("G2 · 能否上 Orin？", "自包含容器跑通：L1 487.7 ms / 2.05 Hz（能跑，但慢）", "#9aa7b8"),
    ("协议核实 · 预算多少？", "20 Hz 控制 × replan=5 ⇒ 每次查询 250 ms（超支 1.96×）", "#9aa7b8"),
    ("G3 + DVFS · 调 replan 行吗？", "replan=10：DVFS 使 L1 587 ms ⇒ 117%；prefetch 0/24（obs 陈旧墙）", "#c0564f"),
    ("G4 · 延迟花在哪？", "prefix 71%（compute-bound）；num_steps 免费但地板 383 ms > 250 ms", "#9aa7b8"),
    ("G5-A · 压 prefix 能到多少？", "FlashRT：INT8 128.6 ms / BF16 178.8 ms；INT8/BF16 1.39× ≈ roofline 预测 1.37×", "#4c8c5a"),
    ("G5-B · INT8 掉精度是校准吗？", "否：24 帧 = 190 帧校准逐位相同；固有量化误差（cos 0.930）", "#c0564f"),
    ("G5-C · 有无无损加速？", "否：BF16 274 ms/100%；cache=2 202/75%；全 INT8 207/75%；enc-only 224/65%", "#c0564f"),
    ("结论 · 保精度实时点", "BF16 + replan=10：282 ms、占空比 56%、闭环 20/20", "#2f6f4f"),
]

fig, ax = plt.subplots(figsize=(7.2, 5.4))
ax.set_xlim(0, 1)
ax.set_ylim(0, len(nodes))
ax.axis("off")
h = 0.78
for i, (title, body, color) in enumerate(nodes):
    y = len(nodes) - 1 - i
    box = FancyBboxPatch((0.06, y + (1 - h) / 2), 0.88, h,
                         boxstyle="round,pad=0.012,rounding_size=0.03",
                         linewidth=1.0, edgecolor=color, facecolor=color + "22")
    ax.add_patch(box)
    ax.text(0.085, y + 0.62, title, fontsize=9.5, weight="bold", color="#222")
    ax.text(0.085, y + 0.30, body, fontsize=8.6, color="#333")
    if i < len(nodes) - 1:
        ax.annotate("", xy=(0.5, y - 0.03), xytext=(0.5, y + (1 - h) / 2 + 0.005),
                    arrowprops=dict(arrowstyle="-|>", color="#888", lw=1.0))
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_logic_chain.png", dpi=300)
plt.close(fig)
print("logic fig done")
