# G5 实验设计：从复现验证到原创调度（FlashRT Orin INT8 + 自适应 prefix 缓存分层调度）

> **状态**：设计稿（2026-11-23）。两方案均待执行；**先做方案 A（简单）**。
> 本文记录 G5 的调研结论、分析定位与两套可执行实验设计。配套调研证据库见记忆 `vla-realtime-edge-deployment-landscape`。

## 0. 背景与定位

### 0.1 调研触发的墙结论修正

G4 roofline + Top2 prefetch 墙曾给出「Orin 上 π0.5 到不了 250ms 实时、实时与准确不可兼得」的结论。2026-11-23 工业界调研**修正了这个表述的强度**：

- **roofline 的判断仍对**：prefix（SigLIP+Gemma2B prefill）compute-bound（AI 266/998 ≫ 脊点 192），**weight-only INT4 零收益**；唯一能挪 prefix 的量化是 **W8A8**。
- **但「Orin 不可实时」过强**：FlashRT 官方 Orin 指南在**同款 AGX Orin 64GB（SM87）**上实测 π0.5：

  | 配置 | 延迟 | 频率 | 精度 |
  |---|---|---|---|
  | naive JAX BF16（本项目 G2） | ~490 ms | 2 Hz | — |
  | FlashRT BF16（已融合） | 193 ms | 5.2 Hz | ref |
  | **FlashRT INT8 W8A8 + cache_frames=1** | **124 ms** | **8.04 Hz** | **cosine 1.000 逐位相等** |
  | FlashRT INT8 + cache_frames=2 | 摊薄 39 ms | 12.2 Hz | cosine 0.991 |

  **124ms < 250ms（replan=5 预算）⇒ 同款 Orin 上 sync replan=5 既实时又准确，prefetch 墙消解。**
- **诚实新口径**：Orin 缺 FP8/FP4 ⇒ 到不了 Thor 的 ~21Hz，但 **INT8 W8A8 + kernel 融合 + CUDA graph + 无损 KV 缓存可达 ~8Hz/124ms 无损 = 够 replan=5 实时**。我们的 490ms 墙是「**naive JAX 实现差距 + 芯片无 FP4**」叠加，非纯芯片不可逾越。roofline 当时估 W8A8 仅 1.37× 偏保守——那是 roof-to-roof 算力乘数，没算 naive JAX 离 roof 的工程差距（实际 ~4×）。

### 0.2 项目贡献定位（含金量落在哪）

**本项目不是造引擎、也不是纯复现**，主交付物 = **Orin 性能解剖 + action-chunk 调度分析**。原创贡献是：

1. **有预测力的分析框架**：roofline 事前命中「W8A8 而非 weight-only INT4 是杠杆」，被 FlashRT 工业实践印证；control-time 不等式 `T_infer ≤ replan/f_control` 被 PhyAI 论文（arxiv 2608.03682）独立同构验证。
2. **实证墙刻画**：prefetch 墙 sync 24/24 vs prefetch 0/24（CI 互不重叠）+ 陈旧机制。
3. **原创调度前沿**（方案 B）：π0.5 on Orin 的「实时 × 准确」Pareto + 破墙阈值 + 自适应缓存门控——FlashRT/PhyAI 均未发表。

**复现（方案 A）只是验证脚注，不是头条**；头条是「分析有预测力 + 原创调度前沿」。

### 0.3 关键调研数据（跨硬件，同 pi05_libero / 2 相机 / 10 步）

| 硬件 | 后端/精度 | 延迟 | 来源 |
|---|---|---|---|
| Orin（本项目） | naive JAX BF16 | ~490 ms | G2 实测 |
| **Orin（同款）** | **FlashRT INT8 W8A8 无损** | **124 ms / 8 Hz** | FlashRT deployment_orin.md |
| Thor | PyTorch BF16 | 132 ms | NVIDIA jetson-ai-lab |
| Thor | TRT FP8+NVFP4 | 49 ms | NVIDIA jetson-ai-lab |
| Thor | FlashRT NVFP4+FA4 | 20.3 ms / 49 Hz | FlashRT |
| RTX 5090 | FlashRT FP4 | 8.75 ms / 114 Hz | FlashRT |

非 Thor 方案：智元 GO-1 用同款 Orin 64GB（ViLLA 架构）、Tesla 自研 FSD 芯片、SmolVLA 450M 消费级、GR00T N1.7 Orin BF16 全 TRT 275ms/16chunk、Figure Helix 双系统（7B@7–9Hz + 80M@200Hz）、PI/Modal 云端 QUIC（10–15ms 开销）。

---

## 1. 方案 A：FlashRT Orin INT8 复现（先做）

### 1.1 目标与角色

- **目标**：在 dog（同款 AGX Orin 64GB / SM87 / JetPack 6.2 / CUDA 12.6）上跑通 FlashRT 的 π0.5 INT8 W8A8 路径，实测延迟与精度，**验证我们 roofline 的预测**（W8A8 有效、可达 ~124ms/8Hz 无损）。
- **角色（诚实）**：这是**复现验证**，给项目提供「优化推理基线」+ 印证 roofline；**不是原创头条**。它为方案 B 提供快推理对照基线。

### 1.2 假设

- H_A1：FlashRT INT8 W8A8 + cache_frames=1 在 dog 上 p50 ≈ 124ms（±20%，DVFS/热态差异），cosine vs BF16 ≈ 1.000。
- H_A2：BF16 参考 ≈ 193ms；INT8 相对 BF16 ~1.5×，相对 naive JAX ~4×。
- H_A3：cache_frames=2 ≈ 12.2Hz、cosine ≈ 0.991。

### 1.3 执行步骤

1. **环境勘察**：dog 上 nvcc / cmake / g++ / PyTorch aarch64 wheel 是否齐备；缺则用 FlashRT docker/ 或装系统 CUDA dev + cmake。
2. **拉源码 + 依赖**：
   ```bash
   git clone https://github.com/flashrt-project/FlashRT.git
   cd FlashRT
   git clone --depth 1 --branch v4.4.2 https://github.com/NVIDIA/cutlass.git third_party/cutlass
   pip install -e ".[torch]"   # 需 Jetson aarch64 PyTorch wheel（CUDA 12.6 兼容）
   ```
3. **build（SM87）**：
   ```bash
   cmake -B build_orin_sm87 -S . -DGPU_ARCH=87 -DFA2_ARCH_NATIVE_ONLY=ON \
     -DFA2_HDIMS='96;128;256' -DFA2_DTYPES='bf16'
   cmake --build build_orin_sm87 -j4   # ~4–6 min
   cp build_orin_sm87/flash_rt_kernels*.so build_orin_sm87/flash_rt_fa2*.so flash_rt/
   ```
4. **PaliGemma tokenizer**：`bash scripts/download_paligemma_tokenizer.sh`（GCS 公开桶，~4.1MiB；openpi 缓存可能已有）。
5. **checkpoint 转换**：FlashRT 吃 **PyTorch** checkpoint（examples 用 `pi05_droid_pytorch`）。我们是 `pi05_libero` JAX ⇒ 需 JAX→PyTorch 转换（openpi `examples/convert_jax_model_to_pytorch.py` 产 model.safetensors）。**🔴 关键兼容性待验证**：`Pi05TorchFrontendRtx` 是否接受 pi05_libero 的 config/norm-stats/action_dim（libero 与 droid 均 7 维动作、2 视图，架构同 pi05，预期兼容但需实测）。
6. **benchmark**：
   ```bash
   FVK_PI05_RTX_FORCE_INT8=1 python3 examples/orin/bench_pi05.py \
     --checkpoint <pi05_libero_pytorch> --preset lossless   # 2cam pool=1 steps=10 cache=1
   # 再跑 --preset production（cache=2）、--preset balanced（steps=5）、--no-int8（BF16 参考）
   ```
7. **精度对拍**：FlashRT 输出 vs 我们 naive JAX 输出，同 obs 同 noise，算 cosine（应 ≈1.000 lossless）。
8. **（可选）闭环验证**：把 FlashRT 包成 websocket server，跑 LIBERO sync replan=5，确认 124ms 下既实时（占空比 ~50%）又准确（成功率 ≈99%）——**直接实证墙消解**。

### 1.4 度量 / 判据

- **度量**：p50/p95/min 延迟、Hz、cosine vs BF16、（闭环）成功率 + 占空比。
- **成功判据**：lossless p50 < 250ms 且 cosine ≥ 0.999 ⇒ 验证 roofline + 墙消解。
- **kill/降级判据**：若 build 或 checkpoint 转换在 SM87 上不可逾越（如 FlashRT 不支持 pi05_libero、PyTorch wheel 不可得）⇒ 记录具体障碍，退化为「引用 FlashRT 公布数字 + 我们 roofline 分析」，不硬磕。

### 1.5 风险与缓解

| 风险 | 缓解 |
|---|---|
| FlashRT 只验证过 pi05_droid，pi05_libero 兼容性未知 | 先小规模 smoke（随机 obs 跑通 + cosine），再上闭环 |
| dog 缺 nvcc/cmake/PyTorch wheel | 用 FlashRT docker 或 jetson-ai-lab pip index 的 aarch64 wheel |
| JAX→PyTorch 转换 norm-stats/adaRMS 对齐 | 转换后先 cosine 对拍 naive JAX，确认数值一致再测延迟 |
| GPU 挂死（dog 有前科） | 先确认重启后干净；benchmark 短跑、采时钟；哨兵只观察不 kill |

### 1.6 原创性边界（诚实）

方案 A 本身是复现，**单独含金量低**。它的价值是：(a) 在我们硬件上独立印证 roofline 预测；(b) 给方案 B 提供快推理基线。**叙事上必须把它降级为验证脚注**，原创头条留给方案 B。

---

## 2. 方案 B：自适应 prefix 缓存分层调度器（原创贡献）

### 2.1 动机（接 roofline）

roofline 指出 **prefix 占 71% 成本**，其中 SigLIP 视觉编码（~100ms）编码的是**场景语义，变化慢**；action expert（29%）需要**新鲜本体感觉**但可复用视觉上下文。⇒ **把慢变的视觉 prefix 缓存降频、让快 expert 高频跑**，是从架构上破墙（与 Figure Helix 分层同思路，但落在 π0.5 单体策略内部）。

### 2.2 核心假设

- **H_B1（前沿优势）**：自适应变化门控的缓存策略，在「实时 × 准确」前沿上**优于固定帧复用**——静态场景复用省算力（如 cache=2），动态场景重算保精度（不像 cache=2 盲目复用掉精度）。
- **H_B2（外科式陈旧）**：只让**慢变的视觉 prefix** 陈旧、保持**本体感觉新鲜**，比整帧 obs 陈旧（prefetch 墙的病根）更保精度。
- **H_B3（破墙）**：自适应缓存把有效推理延迟压到 < 250ms，使 sync replan=5 既实时又准确。

### 2.3 架构与算法设计

**架构**：策略服务维护**每会话视觉 prefix 缓存**（SigLIP 特征 / 图像 token KV）+ 上一帧图像。每次查询：

```
Δ = visual_change(current_image, cached_image)   # 便宜信号，无需跑模型
if Δ < τ:
    reuse cached visual prefix                    # 跳过 SigLIP 重编码
else:
    recompute visual prefix (SigLIP)              # 场景变了，重算
re-embed state + prompt (每步新鲜)
run Gemma2B prefill (over cached-or-fresh visual + fresh state) + action expert
```

**变化门控 Δ（由便宜到贵）**：
- 基线：下采样帧的像素 MAD / SSIM（无模型、~ms 级）。
- 进阶：轻量光流幅值 / 分块差分（捕捉运动）。
- （可选） tiny 学习变化检测器（接后期 Kaggle 微调）。

**门控阈值 τ**：扫描 τ ∈ {0（=每次重算，lossless 基线）, …, ∞（=盲目复用，cache=2 基线）}， traced 出 latency-accuracy 前沿。

**🔴 关键技术问题（需源码核实）**：pi05 把 **state 作为离散 language token 放进 prefix**，故 prefix KV 同时依赖图像与 state。可缓存的应是**视觉部分**（SigLIP 特征 / 图像 token 的 KV），state/prompt token 每步重嵌。需核实 `embed_prefix`/`prefill` 结构，确定「缓存视觉 KV + 增量更新 state token KV」的可行切分（FlashRT cache_frames=2 复用的是 encoder K/V，可参照）。**这是方案 B 的实现核心难点，先做源码勘察 + 最小原型验证可缓存性。**

### 2.4 与已有方法的区别（原创性论证）

| 方法 | 缓存策略 | 我们的区别 |
|---|---|---|
| FlashRT cache_frames=1 | 每次重算（无损） | 我们自适应：静态时省算力 |
| FlashRT cache_frames=2 | 固定复用 1 帧（cos 0.991） | 我们**变化门控**：动态时重算保精度，不盲目复用 |
| VLA-Cache / OxyGen | 稳定视觉 token KV 复用 | 我们给出**自适应门控 + 控制时间预算耦合 + π0.5/Orin 实证前沿** |
| Figure Helix | 双模型分层（需训练快策略） | 我们**单体策略内部** prefix/expert 分层，无需重训 |

**原创点**：自适应变化门控（vs 固定帧）+ 外科式陈旧（视觉 vs 整帧）+ 控制时间预算耦合的调度前沿，落在 π0.5/Orin 具体平台并实证。**推理期可做、基本无需训练**。

### 2.5 实验矩阵

| 轴 | 取值 |
|---|---|
| 缓存策略 | 每次重算（基线）/ 固定复用 1 帧（基线）/ **自适应 τ 扫描** |
| 变化信号 | 像素 MAD / 光流（消融） |
| replan_steps | 5 / 10 |
| num_steps | 10 / 5 / 1（接 quality 轴） |
| sync/prefetch | sync（主）/ prefetch（对照） |

每格测：**成功率（LIBERO spatial，≥100 ep + CI）、平均推理延迟、重算比例、占空比、cosine vs 全重算**。

### 2.6 度量 / 判据

- **成功判据**：自适应策略在前沿上**帕累托优于**固定复用（同延迟下成功率更高，或同成功率下延迟更低）；且存在 τ 使 sync replan=5 占空比 <100% 且成功率 ≈99%（破墙）。
- **kill 判据**：若可缓存性核实失败（state-in-prefix 无法干净切分视觉缓存）⇒ 降级为「SigLIP 特征级缓存」（只省 100ms 视觉编码）或记录架构障碍；若自适应前沿不优于固定复用 ⇒ 诚实记录负结果 + 分析为何（场景动态度分布）。

### 2.7 风险

| 风险 | 缓解 |
|---|---|
| state-in-prefix 可缓存性切分复杂 | 先源码勘察 + 最小原型；退路=SigLIP 特征级缓存 |
| 动态场景陈旧视觉掉精度 | 这正是要测的；τ 扫描 + 成功率 CI 量化 |
| 像素 MAD 门控不够语义 | 消融光流/分块；必要时 tiny 检测器 |
| 实现需改 openpi 模型代码 | 包装 policy 而非改源码（参照 serve_policy_numsteps 注入手法） |

### 2.8 离线侦察结果（2026-11-24，方案 B 第一步）

**目的**：在烧闭环算力前，用真实轨迹量化三件事——缓存能省多少、陈旧代价多大、门控信号能否识别「可安全复用」。

**数据/方法**：BF16（避免 INT8 混淆），抓 2 集真实 LIBERO 轨迹逐控制步图像（task0 80 帧 / task1 110 帧，20Hz）。锚点帧跑全量、其后各帧强行走 `decode-only`（跳过 vision+encoder、复用锚点 encoder K/V），每帧固定噪声，与「每帧全量」参考对比 10×32 raw action 余弦。脚本 `scripts/orin/staleness_divergence.py`、`scripts/sim/gate_signals.py`、`scripts/orin/noise_baseline.py`；数据 `results/g5_flashrt/staleness_div_task{0,1}.jsonl`。

**① 省多少**：full **179.6 ms** vs decode-only **50.1 ms**（省 129.5 ms = 72%，与 G4 prefix 占 71% 吻合——缓存的就是 prefix）。

**② 陈旧代价**（动作余弦，task0 / task1）：

| 陈旧帧数 s | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| cos | 0.963 / 0.978 | 0.920 / 0.958 | 0.863 / 0.925 | 0.760 / — | 0.434 / — |

**噪声基线**（同帧换采样噪声种子）：cos **0.985–0.998**（同种子严格 1.0000）⇒ s=1 已略超自然噪声，s≥2 明显超出，s=5 已远超。**结论：视觉 prefix 1 帧以上的陈旧对动作是实质扰动，不是噪声级误差。**

**③ 门控信号**（Spearman 与 cos；阈值下的复用率/平均 cos）：

| 信号 | spearman (t0/t1) | 操作点 | 复用率 | cos (p10) |
|---|---|---|---|---|
| 整帧 MAD | −0.79 / −0.76 | <1.0 | 14% | 0.991 / 0.997 (0.974/0.987) |
| | | <2.0 | 22% / 28% | 0.977 / 0.980 (0.910/0.963) |
| **wrist 视角 MAD** | −0.51 / −0.25 | **<1.0** | **10% / 9%** | **1.000 / 1.000 (1.000)** |
| | | <2.0 | 11% / 10% | 0.999 / 1.000 |
| patch 静态比例 | — | >0.8 | 91% | 0.768 / 0.868（**饱和失效**） |

**④ 负结果（重要）**：**等复用率下，整帧 MAD 门控并不优于盲目轮换**——task0 门控 36% 复用 cos 0.949 vs 盲目 s=1（50% 复用）0.963；task1 门控 51% 0.960 vs 盲目 0.978。⇒ **H_B1（自适应门控帕累托优于固定复用）在整帧像素信号下不成立**，与 Gated VLA-Cache 否定 action-delta 门控的结论同向。

**⑤ 正面发现（H_B2「外科式陈旧」部分成立）**：**wrist 视角（腕部近景，≈本体感觉代理）的变化是「必须刷新」的高精度信号**——wrist MAD<1 的帧复用严格无损（cos=1.000，p10×3 全 1.000）；而整帧 MAD 被静态背景稀释，只能当低精度排序信号。合理策略是**wrist 精度门（保无损）+ 陈旧上限（保安全）**，而非单一像素阈值。

**🔴 叙事重定位（由数据驱动）**：sync replan=5 下每次查询的 obs 都是新的，**`cache_frames=2` 的交替 decode-only 实际让每两个查询中有一个用「5 帧陈旧」prefix（s=5, cos≈0.76）** ⇒ 盲目开缓存很可能显著伤精度——这正是门控的真实价值场景（默认全量、仅在 wrist 静止时复用）。

**闭环 A/B（BF16、replan=5、seed 7、每 task 10 集，cache_frames=2 vs 1）**：

| 配置 | task0 | task1 | 合计 | server L1 | 备注 |
|---|---|---|---|---|---|
| cache_frames=1 | 10/10 | 10/10 | **20/20**（CP95 [83.2, 100]） | ~274 ms | 基线 |
| cache_frames=2 | 8/10 | 7/10 | **15/20 = 75%**（CP95 [50.9, 91.3]） | ~202 ms | 5 个失败**全部**跑满 230 步超时 |

⇒ 延迟降 26%（274→202ms），成功率 100%→75%（−25 pp），方向与离线预测一致（陈旧 prefix 让策略抓错、卡死到超时）。**统计诚实**：两组 CP95 CI 重叠、Fisher 双侧 p=0.140，n=20 vs 20 **未达显著**——可写「两个 task 都降（8/10、7/10）、失败模式一致（全超时）、机理与离线曲线吻合」，不能写「已证显著掉点」；要钉死需扩到每臂 50+ 集或改用逐 chunk 动作误差的配对指标。证据：`results/g5_flashrt/closedloop_bf16_cache{1,2}_n10.jsonl`、`server_bf16_cache{1,2}_n10.log`。

**下一步**：闭环 A/B（replan=5，cache_frames=2 vs 1）量化成功率损失，再验证 wrist-gate 是否能「零损失地」拿到复用。

---

## 3. 排序与叙事整合

- **依赖**：A 先（简单，验证 roofline + 给快推理基线）→ B 后（原创，建立在 A 的快推理认知上）。
- **文档修正**（无论 A/B 进度）：REPORT.md / demo 页的「Orin 不可实时 / 实时与准确不可兼得」须改为「**naive JAX 撞墙；INT8+工程可达 8Hz 实时（FlashRT 已证、我们复现验证）；自适应分层调度进一步破墙（方案 B）**」。
- **最终叙事**：「系统诊断主流 VLA 边缘实时瓶颈 → 建立有预测力的分析框架（roofline + control-time 不等式，被工业界/顶会独立验证）→ 实证墙与解法 → 原创自适应调度前沿」。含金量在**分析原创 + 调度原创**，复现是脚注。

## 4. 方案 A 执行结果（2026-11-23，dog Orin 32GB）

**✅ 核心结果：FlashRT π0.5 INT8 W8A8 无损路径在 dog 复现成功。**

| 配置 | p50 | p95 | Hz | 备注 |
|---|---|---|---|---|
| naive JAX BF16（G2 基线） | ~490 ms | — | 2.05 | 本项目原始 |
| FlashRT BF16（融合+CUDA graph） | 178.8 ms | 179.2 | 5.59 | `--no-int8` |
| **FlashRT INT8 W8A8 + cache_frames=1（无损）** | **128.6 ms** | 128.9 | **7.77** | `--preset lossless`，Actions (10,7) ✓ |

**加速链分解（验证 roofline）**：
- INT8 / FlashRT-BF16 = 178.8/128.6 = **1.39× ≈ roofline 预测的 W8A8 算力乘数 1.37×** ⇒ **roofline 被精确验证**。
- naive JAX / FlashRT-BF16 = 490/178.8 = **2.74×** = kernel 融合 + CUDA graph 消除的工程差距（naive JAX 离 roof 远）。
- naive JAX / INT8 = 490/128.6 = **3.81×** 总加速。
- **128.6ms < 250ms（replan=5 预算）⇒ 同款 Orin 上 sync replan=5 实时可行**，墙消解（与调研修正一致）。
- 对照 FlashRT 公布 64GB 结果 124ms/8.04Hz：我们 32GB 得 128.6ms/7.77Hz，微差（内存带宽/热态/DVFS），量级一致。

**Setup 踩坑记录（可复现）**：
1. host cmake 3.22 太旧（需≥3.24）+ torch wheel 下载限速 ⇒ **改用 openpi 容器**（自带 torch 2.11 CUDA/Orin、cmake 3.31、nvcc 12.6、sentencepiece）。
2. cmake 缺 pybind11 ⇒ 容器 pip 装；cmake 错用 /usr/bin/python3 ⇒ 改 `/opt/venv/bin/python3` + 显式 `pybind11_DIR`。
3. FA2 hdim256（非因果+因果）编译极慢（Orin ARM ~40min 总 build）。
4. **checkpoint 转换 OOM**：dog 是 **32GB**（FlashRT 在 64GB 验证），float32 restore 峰值~30GB 被杀；bf16 restore 仍 OOM。**解法=低内存转换**：bf16 restore + `torch.from_numpy` bf16→float32 shim + **跳过完整 PI0Pytorch 模型构建**（slicing 已产 HF 名 state dict，直接 `save_file`）+ `.contiguous()`，峰值~22GB 通过。
5. **tied weights**：save_file 不含 `lm_head.weight`（PaliGemma tied 到 embed_tokens）⇒ 补 `lm_head.weight = embed_tokens.weight.clone()`。
6. 产物：`pi05_libero_pytorch/model.safetensors`（6.7GB bf16）+ config.json + assets。脚本存 `/home/vision/chenrunbin/g5_flashrt/FlashRT/`（patch_lowmem.py / run_lowmem.sh / bench_*.sh）。

**闭环验证（2026-11-24）+ 根因 A/B**：FlashRT 包成 openpi 协议 websocket server（`flashrt_server.py`），pc-3070 跑 LIBERO sync replan=5。
- **坑1（已修，非根因）**：初版 adapter 把 client 原始 state 塞进 prompt。但 **pi05_libero 配置 `discrete_state_input=False` ⇒ 根本不用 state**（`TokenizePrompt` 置 state=None，纯视觉+语言）。传 state 会加模型未见过的 "State:" token。修复=set_prompt 不传 state。
- **坑2（真根因）= INT8 量化敏感性**：去 state 后 task1 仍掉。BF16/INT8 A/B（task0+task1 各 5ep）：

  | 模式 | task0 | task1 | 闭环 server_L1 |
  |---|---|---|---|
  | INT8 W8A8 | 5/5 | **2/5** ✗ | ~205 ms |
  | BF16 | 5/5 | **5/5** ✓ | ~274 ms |

  ⇒ **BF16 修好 task1，INT8 是掉精度根因**。FlashRT 宣称「cache_frames=1 逐位无损」是 INT8≈BF16 的**数值**近似，但**闭环成功率不无损**——INT8 小误差在控制中累积，特定 task（task1）掉到~40%（旧 100ep INT8 run task1 5/10 一致）。
- **诚实结论（精度-速度权衡）**：① INT8 128ms(bench)/~205ms(闭环) 实时✓ 但部分 task 精度✗；② BF16 精度✓ 但闭环~274ms（replan=5 预算 250ms 贴边/略超，replan=10 预算 500ms 则实时✓）。**「无损 INT8 破墙」需要限定**：INT8 破延迟墙但有精度代价；BF16+replan=10 是另一条保精度破墙路。
- **研究价值**：这恰是「边缘 VLA 量化的精度-速度-实时三维权衡」的实证发现，比单纯「复现 128ms」更有料，接论文叙事。
- **真实数据校准复验（2026-11-24，闭环）**：为排除「INT8 scale 失配」这一解释，从 LIBERO task1 真实闭环采 **24 帧**（rot180+resize224，prompt 同 task1）作校准集，经 `FLASHRT_CALIB_OBS` 注入 server 重跑 task0+task1 各 5ep。

  | 校准方式 | task0 | task1 | 结论 |
  |---|---|---|---|
  | dummy（随机） | 5/5 | 2/5 | 基线 |
  | **真实 24 帧** | 5/5 | **1/5** | 未挽回 |
  | BF16（无量化） | 5/5 | 5/5 | 参考 |

  ⇒ **真实校准未挽回 task1**。1/5 与 dummy 的 2/5 在 n=5 下无统计区分度（**不可解读为「真实校准更差」**），但都远低于 BF16 的 5/5。结合旧 100ep INT8 run（task1 5/10）与 dummy smoke（2/5）三次独立观测，**稳健结论=INT8 对 task1 有实质精度损失（约 20–50% 区间），且非校准失配所致**；task0 在所有 INT8 配置下始终满血。
- **对「无损」口径的限定**：FlashRT 的 cache_frames=1「无损」指 **INT8 单步输出 ≈ JAX BF16 参考**（cosine 1.000 是相对我们的 naive JAX 输出），属**单步数值近似**；闭环控制中每步小误差累积，特定 task（task1）成功率显著下降。⇒「数值无损」≠「任务无损」，须分开表述。
- **INT8 精度归因（2026-11-24，源码核实 + 对拍实验）**：曾怀疑「校准数据太少/选得不对」是掉精度主因，**已排除**：
  1. **源码**：`calibrate()` 对 INT8 decoder 路径**强制只取第一帧**（`_calibrate_single_frame(obs_list[0])`，注释 "INT8 decoder path uses runtime-dynamic activation scales"）——我们传 24 帧实际只用了 1 帧；日志 `Calibration + graph capture complete`（单帧路径文案）佐证。视觉 SigLIP 静态 INT8 **永久禁用**（`_use_int8_vision_static=False`，源码实测静态版 cosine 0.991→**0.282**）；encoder 静态 INT8 为 opt-in 默认关（源码自称单样本冻结 scale 会把 cosine 掉到 0.93–0.98）。默认配置下**激活量化全是运行时动态 per-row/per-token，权重预量化 per-channel**。
  2. **对拍实验**（task1 真实 60 帧、固定噪声、raw action 32 维）：INT8 换校准帧（第 0 帧 vs 第 55 帧）后输出差异 max|Δ|=2.17，**与「同校准帧换进程重跑」的差异（max|Δ|=2.07）同量级**（同帧两次可逐位相同、第三次又不同 ⇒ **INT8 有跨进程不确定性**，疑 autotune 选核）。⇒ 校准帧选取无可区分影响。
  3. **INT8 vs BF16 动作余弦稳定在 mean 0.930（min 0.59，p10 0.89）**，重复出现 ⇒ **精度损失是固有的权重 INT8 + 动态激活量化误差**，靠加校准数据无法挽回。
  4. **模块级消融**（task1 60 帧、固定噪声、同一进程口径）：

     | 配置 | 延迟 p50 | vs BF16 动作余弦 mean / min |
     |---|---|---|
     | BF16 | 180.5 ms | 1.0 |
     | **仅 encoder INT8**（decoder BF16） | **147.3 ms** | **0.951 / 0.584** |
     | 全 INT8 | 130.1 ms | 0.930 / 0.592 |

     ⇒ encoder INT8 拿走 **2/3 加速**（180→147，占总加速 66%），精度损失 encoder/decoder 各约一半；无「近乎无损」中配。**注意校准路径差异**：`仅 encoder INT8` 时 `use_int8_decoder=False` ⇒ `calibrate()` 走 **multi-frame 路径（N 帧 + percentile 99.9）**，真实使用全部校准帧；只有全 INT8 才退化为单帧。
  5. **校准数据量/选的终极对照**（encoder-only INT8，task1 60 帧）：

     | 校准集 | vs BF16 cos mean / min | 与 190 帧输出对比 |
     |---|---|---|
     | 单帧（1） | 0.9513 / 0.5836 | max\|Δ\|=0.0078，cos 1.00000 |
     | 多帧 24 帧 | 0.9513 / 0.5836 | max\|Δ\|=0.008 |
     | 多帧 190 帧（task0+task1 全量真实观测） | 0.9513 / 0.5836 | — |

     **24 帧 vs 190 帧逐位相同（cos 1.00000，max\|Δ\|=0）**。源码解释：multi-frame 路径只把 amax 汇总写进 `fp8_act_scales`（**FP8 专用**），INT8 的激活量化走运行时动态 kernel，**不读校准 scale**。
     ⇒ **「校准数据太少/选得不对」已被彻底排除：在本仓库的 INT8 路径上，校准数据对精度的影响为零。** 精度损失 = 权重 INT8 + 动态激活量化误差（固有）。
  - 证据：`scripts/orin/int8_calib_ab.py`、`results/g5_flashrt/acts_*.npy`（bf16_t / int8_c0 / int8_c0b / int8_c0c / int8_c55 / int8_enc / int8_full_t / enc_c24 / enc_c190）。
- **encoder-only INT8 闭环（2026-11-24，replan=5、seed 7、每 task 10 集）**：既然全 INT8 只取单帧校准、而 encoder-only 走多帧校准且离线 cos 更高（0.951 vs 0.930），它是「可能两全」的候选。

  | 配置 | task0 | task1 | 合计 | server L1 |
  |---|---|---|---|---|
  | BF16（基线） | 10/10 | 10/10 | 20/20 | 274 ms |
  | **仅 encoder INT8** | **10/10** | **3/10** | **13/20** | 224 ms |
  | 全 INT8（n=10 补充） | 10/10 | 5/10 | 15/20 | 207 ms |

  ⇒ **encoder INT8 就足以打崩 task1**（3/10，Fisher vs BF16 p=1e-4），与全 INT8（2/5、1/5）同量级；**task0 在所有 INT8 配置下满血（25/25）**。合并所有 INT8 配置的 task1：6/20 vs BF16 20/20，**Fisher p=3.3e-6**。
  - **离线动作余弦是弱代理**：enc-only cos 0.951 仍 3/10、全 INT8 cos 0.930 也 2/5——在本任务上，0.93 与 0.95 的差异不转化为成功率差异；task1 对动作扰动近「刀锋敏感」。
  - **结论（可写进简历/论文）**：**不存在「省时且不掉点」的 INT8 配置**——INT8 进 encoder 即掉 task1，进 decoder 再省 17ms 但不再额外掉多少；**BF16 是唯一保精度的路径**。INT8 的适用边界 = 对误差不敏感的 task（task0 类）。
  - 运行间波动提醒：INT8 task1 三次测量为 2/5、1/5、3/10（跨不同校准/模块配置，也含跨进程不确定性），单次小样本不可下结论。
  - 证据：`results/g5_flashrt/closedloop_encint8_n10.jsonl`、`server_enc_int8_n10.log`。
- **DVFS 掉频复验（2026-11-24，两轮独立复测一致）**：闭环 server L1（INT8 ~205 / BF16 ~274）显著高于 bench（128.6 / 178.8）。用同一 pipe、固定输入、在两次推理间插入 sleep 模拟闭环间隙（replan=5 ⇒ 250ms、replan=10 ⇒ 500ms），每档 15 次取 p50：

  | 配置 | 无间隙（bench 口径） | 150ms 间隙 | 250ms 间隙（r=5） | 500ms 间隙（r=10） |
  |---|---|---|---|---|
  | INT8 W8A8 | 129.1 | 145.9 | **170.4** | 183.8 |
  | BF16 | 180.1 | 191.4 | **197.4** | 230.9 |

  ⇒ ① bench 的 128.6/178.8 是**连续运行（GPU 保持 boost）**的下界；真实控制间隙让 GPU 掉频，replan=5 下 INT8 ~170ms、BF16 ~197ms——与 G3「同步闭环 L1 因 DVFS 504→587ms」是同一机制的独立复现。② 缺口仍未完全解释：闭环实测（206/274）比 250ms 间隙复现（170/197）还高 **~36/77ms**，来自 server 路径或集间边界（prompt 已做变化才 set_prompt 的缓存），**列为待剖面项**。③ 因此「BF16 实时」只能说：**连续控制 + 固定间隙下 197ms<250ms**；实测闭环数字更高，不作过度声称。
- **待补**：① 全量 100ep BF16 + INT8 各跑拿稳健 CI（把「20–50%」收窄成可信区间）；② 精度对拍 cosine 量化 INT8 单步误差幅度；③ 闭环 server 路径 ~36/77ms 缺口剖面（逐段计时）。

**原始日志**：`results/g5_flashrt/`（bench_lossless_int8 / bench_bf16_reference / closedloop_int8_nostate_smoke / closedloop_bf16_smoke / closedloop_int8_statebug_partial / closedloop_int8_realcalib_smoke / dvfs_gap_int8_bf16）。

### 4.6 四组同口径对比（G5 前沿表，2026-11-24）

**口径统一**：BF16 基座（INT8 臂除外）、replan=5、seed 7、task0/task1 各 10 集（同一组 10 个初始化状态）、LIBERO spatial、lib 默认 230 步上限。

| 臂 | task0 | task1 | 合计 | server L1 | 失败形态 |
|---|---|---|---|---|---|
| **BF16（基线）** | 10/10 | 10/10 | **20/20 = 100%** | 274 ms | — |
| **cache_frames=2（BF16）** | 8/10 | 7/10 | **15/20 = 75%** | **202 ms** | 5 个全部 230 步超时 |
| **全 INT8 W8A8** | 10/10 | 5/10 | **15/20 = 75%** | 207 ms | 5 个全部 230 步超时 |
| **仅 encoder INT8** | 10/10 | 3/10 | **13/20 = 65%** | 224 ms | 7 个全部 230 步超时 |
| **BF16 + 视觉池化 pool=2** | 9/10 | 7/10 | **16/20 = 80%** | **138.7 ms** | 4 个全 230 步超时（含 task0 ×1） |

**统计（Fisher 双侧精确检验）**：合计 vs BF16 20/20 —— cache=2 **p=0.047**、全 INT8 **p=0.047**、仅 encoder INT8 **p=0.008**；仅 encoder vs 全 INT8 p=0.73（无差别）。仅看 task1：cache=2 p=0.21（不显著）、全 INT8 p=0.033、仅 encoder p=0.003。

**读法与结论**：
1. **task0 对所有变化免疫（四臂全 10/10）**；掉点全部集中在 task1 ⇒ 效果是 **task 相关**，不是全局能力崩塌。
2. **延迟与成功率的前沿**：保活/稳态口径下 207.5 ms/100%（BF16 + replan=5）与 282 ms/100%（replan=10，含静默口径 274 ms/100%）；202–207 ms/75%（cache=2 ≈ 全 INT8）；**视觉 2×2 池化 138.7 ms/80%**（唯一同时支配 cache=2 与全 INT8 的点，但 task0 也掉 1 集 ⇒ 语义变粗的全局损失）。「仅 encoder INT8」被全 INT8 支配，无使用价值。
3. **不存在「无损加速」配置**：两类杠杆（视觉缓存 / INT8 量化）都是「约 −25% 延迟 ⇄ task1 −25~35 pp」，且失败形态一致（策略抓错→230 步超时）。
4. 口径提醒：L1 含 DVFS 间隙效应（§4 DVFS 复验），bench 连续运行值为 178.8/130.1（BF16/全 INT8）；INT8 有跨进程不确定性（§4 归因），单臂 n=10 只够给出 ±20 pp 量级的分辨力。

## 5. 参考文献精读与论文可行性评估（2026-11-24）

### 5.1 关键参考文献（精读，明确重叠与缝隙）

| 论文 | arxiv / venue | 核心方法 | 与本项目重叠 |
|---|---|---|---|
| **VLA-Cache** | 2502.02175 / **NeurIPS 2025**（153 引） | training-free 自适应视觉 token KV 缓存：①像素余弦相似度检测静态 patch（τ=0.996）复用 KV ②任务相关 patch（高 text-to-vision attn）强制重算 ③按层 attn 熵自适应复用比例。1.7× CUDA、+15% 控制频率、成功率几乎不掉。LIBERO+SIMPLER+真机 | **≈方案 B 核心**（自适应视觉缓存+像素门控）已被发表 |
| **Gated VLA-Cache** | 2608.10824 / UTokyo | 在 VLA-Cache 上加**神经内省门控**：action token top-1/top-2 **logit margin**（模型置信度）低→失效缓存重算。自调节（难任务 24% 步触发），恢复盲目缓存掉的精度 100%+、保留 80% 算力，帕累托最优。OpenVLA/OFT，4 LIBERO suite，A100 | **「自适应门控」也已发表**；且**明确测试并否掉 action-delta（运动量）门控**（认为运动信号只反映相位、不反映不确定性） |
| **OxyGen** | 2603.14371 | 多任务 VLA 统一 KV 管理：跨任务 prefix KV 共享 + continuous batching，3.7×、70Hz | 侧重多任务并行，非单任务缓存 |
| **RTC** | 2506.07339 / Black et al（392 引） | PI 实时 chunking：async 执行 + **观测引导 denoising 校正**（ΠGDM+inpainting）处理 obs 陈旧 | 正是我们 prefetch 墙的工业界解法 |
| **PhyAI** | 2608.03682 | control-time roofline `L_overlap=max(L_inf,L_env)` + 统一 runtime + 加速分类（QuantVLA/ActQuant/EfficientVLA/VLA-Pruner/SnapFlow…） | **我们的 control-time 框架被独立覆盖** |
| FlashRT | github | 手写 kernel+融合+CUDA graph+INT8 W8A8，Orin/Thor/RTX | 方案 A 复现对象 |

### 5.2 诚实可行性评估

**核心判断：自适应视觉 KV 缓存 + 门控的思路已被 VLA-Cache（NeurIPS）与 Gated VLA-Cache 发表，方案 B 核心非新颖。** 但存在一个真实窄缝隙：

- VLA-Cache / Gated VLA-Cache 均针对 **autoregressive VLA**（OpenVLA，离散 action token）；Gated 的 logit margin **依赖离散 action token softmax**。
- **π0.5 是 flow-matching（连续动作、无 action token logits）⇒ Gated 门控信号不适用**。
- 且它们都在 **A100 数据中心**测，**未碰边缘实时截止期**。

| 目标 | 可行性 | 说明 |
|---|---|---|
| 技术报告/博客（portfolio） | ✅ | 完全可行、有价值 |
| arxiv preprint | ✅ | 可行，需清晰差异化 |
| Workshop（CoRL/ICRA/MLSys）/ RA-L systems | 🟡 | 靠 flow-matching 门控 + edge deadline + 扎实实验 |
| 顶会主会（NeurIPS/CoRL main） | 🔴 | 核心已发表，新颖性增量，难 |

**最硬资产不是方案 B，而是系统/测量研究**：roofline（prefix compute-bound + weight-only INT4 零收益，FlashRT 1.39× 验证）+ prefetch 墙量化（CI）+ control-time 框架 + Orin sm_87 实证。定位应为 **systems/measurement 论文**，非新算法突破。

### 5.3 方案 B 新颖性修正（flow-matching 专属）

据 §5.1，方案 B 门控信号修正（**放弃以本体感觉为主门控**——Gated 已论证运动信号有盲区）：

- **主门控 = flow-matching 内禀信号**：denoising 残差范数 / flow 速度（每步去噪增量大小，反映模型在该观测下的不确定性，类比 logit margin 但适用于连续动作）。残差大→场景关键→重算；小→可复用。**填 Gated VLA-Cache 留下的 flow-matching 空白**。
- **截止期耦合（独有）**：重算赶得上 `replan/f_control` 就重算（新鲜），否则复用（保实时）——把缓存决策挂到 control-time roofline。
- **本体感觉 = 辅助信号**（预测视觉变化），非主门控。
- **两级缓存**：Tier1 SigLIP 特征精确缓存（像素门控，零误差）；Tier2 prefix KV 近似缓存（flow 内禀门控）。
- **成败关键（先验证）**：flow 残差门控是否真比像素门控好（帕累托优于 VLA-Cache）。若不好 ⇒ 方案 B 新颖性不足，降级为复现+测量研究。

## 6. 来源

- FlashRT Orin 指南 https://github.com/flashrt-project/FlashRT/blob/main/docs/deployment_orin.md
- FlashRT USAGE / bench_pi05.py https://github.com/flashrt-project/FlashRT/blob/main/USAGE.md
- NVIDIA Jetson AI Lab《OpenPi π0.5 on Thor》https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/
- PhyAI 论文 https://arxiv.org/html/2608.03682v2
- Seeed《GR00T N1.7 全 TRT on AGX Orin》https://wiki.seeedstudio.com/deploy_full_weight_gr00t_n1.7_tensorrt_jetpack7.2_agx_orin/
- Figure Helix https://www.figure.ai/news/helix ；Modal/PI https://modal.com/blog/physical-intelligence-runs-real-time-remote-inference-for-robotic-control-on-modal
- 完整证据库见记忆 `vla-realtime-edge-deployment-landscape`
- VLA-Cache（NeurIPS 2025）https://arxiv.org/abs/2502.02175
- Gated VLA-Cache（神经内省门控）https://arxiv.org/abs/2608.10824
- OxyGen（多任务 KV 管理）https://arxiv.org/abs/2603.14371
- RTC（PI 实时 chunking）https://arxiv.org/abs/2506.07339
- OpenVLA-OFT https://arxiv.org/abs/2502.19645 ；SmolVLA https://arxiv.org/abs/2506.01844