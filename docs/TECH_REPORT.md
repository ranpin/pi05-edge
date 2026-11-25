# π0.5 在 Jetson AGX Orin 上的实时性解剖：预测、复现与调度前沿

> **状态**：**定稿 v1.0（2026-11-26）**。定位为 **systems / measurement**：不做新模型、不训练，贡献是「可预测的分析框架 + 可复现的实测前沿 + 一组被证否的优化路径」。
> 数据全部来自本项目实测；推导值、未测项与口径差异逐条标注。方法细节见 [METHODOLOGY.md](METHODOLOGY.md)，踩坑记录见 [PROBLEMS.md](PROBLEMS.md)，呈现页见 [REPORT.md](REPORT.md)。

---

## 摘要

我们把 Physical Intelligence 的 π0.5（openpi `pi05_libero`，flow-matching VLA）部署到 Jetson AGX Orin（sm_87），回答一个**可量化**的问题：**主流 VLA 在边缘芯片上能否进入实时控制环？瓶颈是什么？哪些优化真的有效？**

结论分三层：

1. **分析框架有预测力**。基于实测设备峰值（bf16 29.2 TFLOPS / int8 40.0 TOPS / 152.1 GB/s）的 roofline 判定：prefix 两段（SigLIP AI=266、Gemma-2B prefill AI=998）都是 **compute-bound**，weight-only INT4 对 prefix **零收益**，唯一能挪动 prefix 的是 **W8A8**。工业实现 FlashRT 恰好选择 W8A8：它在我们同款 Orin 上把推理从 naive 487.7 ms 压到 **128.6 ms（7.77 Hz）**，INT8/BF16 = **1.39×**，与 roofline 预测的 **1.37×** 相差 1.5%。
2. **「实时 × 准确」是一条可量化的前沿，不是一句口号**。**官方规模复现**：BF16 在 libero_spatial 跑满 **500 轮（10 tasks × 50）= 494/500 = 98.8%（CP95 [97.4, 99.6]）**，**与官方报告的 98.8 完全一致**，L1 207 ms。全量同口径前沿（每臂 100 轮）：BF16 **207 ms / 99%**；视觉缓存 cache_frames=2 **157 ms / 78%**；全 INT8 **147 ms / 72%**；视觉 2×2 池化 **135 ms / 72%**；池化 + replan=10 **137 ms / 77%**。三个加速臂彼此无差别（p=0.41–0.52），与 BF16 显著分离（p≤1.7e-6）；掉点分散在 6–9 个任务上，非单一敏感任务。**跨套件**（libero_10，官方 92.4）：BF16 94% → cache=2 67% / INT8 68%（−26~−27 pp，p≤3.2e-6）；**跨 seed**（7/8/9）：BF16 99/97/100%，cache=2 78/71/72%，差距稳定 −21~−28 pp。
3. **无损的实时操作点存在，且官方协议下也成立**。BF16 在 **replan=5**（官方协议、预算 250 ms）与 **replan=10** 下均 **99–98.8%（100 轮 / 500 轮）**、稳态 L1 **207 ms**（保活口径；物理机 250 ms 间隙 220–229 ms）⇒ 占空比 83%（r=5）/ 41%（r=10）。长空闲后首查 ~405 ms，可用保活或锁频消除。**工程优化（naive 闭环 587→282 ms，2.1×）使 replan=10 从「不可行」变为「舒适可行」，不需要任何量化。**

报告同时如实呈报两条负结果：INT8 的精度损失与**校准数据无关**（全 INT8 校准只取首帧、激活量化走运行时动态 scale；24 帧与 190 帧校准输出逐位相同）；自适应缓存门控（整帧像素信号）**不优于**盲目轮换——与 Gated VLA-Cache 对运动量门控的否定结论同向。

**诚实边界**：纯仿真（LIBERO spatial + libero_10 两个套件）；基线已达官方规模（500 轮，98.8%），前沿臂为 100 轮 × 3 seeds（CP95 ±5–10 pp）；仅 libero_object/goal 未覆盖；无真机；「实时」是「机器人时间预算 vs 实测墙钟」的算术，不是真机控制验证。

---

## 1. 引言

π0.5 是主流 VLA 之一：视觉-语言 backbone（SigLIP + Gemma-2B）编码观测与指令，flow-matching action expert（Gemma-300M）生成 action chunk。其在数据中心 GPU 上的推理成本早已不是问题，但在边缘芯片（Orin 级算力、无 FP8/FP4）上能否满足控制环的实时约束，缺少公开的、可复现的实测答案。

工程界常见的说法是「上一代芯片跑不动，换 Thor」。我们想验证的问题更具体：

- 推理时间到底花在哪？哪一段可以用什么手段压缩、压缩幅度多少？
- 量化/缓存这类「免训练」优化，在**闭环成功率**上到底付出多少代价？
- 给定芯片与控制协议，是否存在（延迟, 成功率）都令人满意的操作点？

**贡献**：
1. 一个被工业实现验证的 roofline 判据（预测 W8A8 是唯一杠杆，实测 1.39× ≈ 预测 1.37×）；
2. 一张可量化、同口径的「延迟 × 成功率」四臂前沿，含失败模式与统计检验；
3. 两条负结果及其机制归因（INT8 校准无关性、缓存门控无优势），省掉后来者的重复投入；
4. 一个无损实时操作点（BF16，replan=5 与 10 均 99%/207 ms）及其推理链（工程优化使闭环 L1 587→282 ms、占空比 117%→56%）。

---

## 2. 系统与实验方法

### 2.1 I/O 三层次（先讲清输入输出）

| 层次 | 输入 | 输出 | 说明 |
|---|---|---|---|
| **① 运行时系统**（部署后每个查询） | 2 路 RGB（base 224×224、wrist 224×224，uint8）+ 指令文本 | action chunk `(10, 7)`（Δxyz / Δrpy / gripper） | LIBERO 协议：20 Hz 控制、每 `replan_steps` 步重规划；**pi05_libero 不用本体感觉**（`discrete_state_input=False`） |
| **② 构建流水线**（我们做的工程） | JAX 官方 checkpoint（`pi05_libero`） | ① PyTorch `model.safetensors`（6.7 GB bf16，含 tied `lm_head`）② SM87 INT8/FA2 kernels（`.so`） | JAX→PyTorch 低内存转换（32 GB 机，峰值 ~22 GB）；FlashRT 手写 kernel 按 sm_87 现场编译 |
| **③ 评测** | LIBERO spatial 10 个任务、每任务固定初始状态（seed 7） | 成功率（环境 `done`）、L1/L2 延迟 | 官方 eval 无实时 pacing：**成功率与延迟是两条独立的轴**，必须分开报告 |

**数量账**：prefix 长度 = `n_views × 256`（SigLIP image tokens）+ prompt 槽位（pi05 上限 200；实际指令约 18–20 token，padding 白算约 20% prefill）；action horizon = 10 步 × 7 维。**不做什么**：不训练、不微调、不输出轨迹级控制指令；只做推理部署、性能解剖与调度实验。

### 2.2 设备、软件与来源（全部实测取自环境）

| 项 | 型号/版本 | 备注 |
|---|---|---|
| 推理设备 | Jetson AGX Orin **32 GB**（sm_87，JetPack 6.2 / L4T r36.4） | 与 FlashRT 公布的 64 GB 版同架构 |
| 容器 | `openpi:r36.4.tegra-aarch64-cu126-22.04-openpi` | torch 2.11.0、CUDA 12.6.85、cmake 3.31.10 |
| FlashRT | `github.com/flashrt-project/FlashRT` **@ ee0408c**（2026-11-23） | ≈ main 分支，**未 pin tag**（可复现性缺口） |
| CUTLASS | v4.4.2 **@ da5e086** | INT8 GEMM / FA2 依赖 |
| 模型 | openpi `pi05_libero`（官方 checkpoint） | 用官方权重；openpi 本体 pin 在 `215abfb` |
| 仿真机 | 消费级 x86 GPU 机（Ubuntu 24.04，Python 3.10，MuJoCo osmesa） | 与推理机跨机 websocket |

### 2.3 指标与口径

- **L1**：server 侧单次推理墙钟（不含网络）；**L2**：client 侧 obs→action 端到端（L2−L1 ≈ 5–7 ms）。
- **L1 不是常数**：受 GPU DVFS 影响。bench 口径为**连续运行**（GPU 保持 boost）；闭环口径每 `replan` 个控制步才有一次推理，间隙掉频。本报告两口径分列（见 §3.2）。
- **实时判据**：`T_infer ≤ H / f_control`（H = replan_steps，f_control = 20 Hz）⇒ replan=5 预算 250 ms、replan=10 预算 500 ms；占空比 = L1 / 预算。
- **统计**：成功率给出 Clopper-Pearson 95% CI；臂间比较用 Fisher 双侧精确检验。
- **评测规模分级**（写作与引用时必须标注）：LIBERO 官方协议为每套件 **10 tasks × 50 初始状态 = 500 轮**。本报告的「99% 复现」= **100 轮（10×10）**，即官方规模的 1/5，CP95 CI 宽 ±5 pp ⇒ 属**校准级**（证明评测管线与官方一致），不是全量复现；G5 前沿各臂为 **100 轮（10 tasks × 10，CI ±5–10 pp）** ⇒ 与校准同级；20 轮的两任务筛查（早期实验）仅作方向参考，pool=2 的 80% 全量后变为 72% 即是例证。

### 2.4 实验逻辑链

![图 1](assets/fig1_logic_chain.png)

**图 1 · 实验逻辑链（每轮结论逼出下一轮问题）**
**读法**：自上而下每一框是一轮实验，框内第一行是问题、第二行是实测结论；颜色=结果性质（灰=中性事实，红=此路被否/撞墙，绿=正向结果）。
**图例**：G2=首次上机推理；G3=跨机闭环 + DVFS + prefetch 墙；G4=延迟分解 + quality 轴 + roofline；G5-A/B/C=复现 / INT8 精度归因 / 四臂前沿。
**结果**：链条从「能跑但 2 Hz」出发，经「250 ms 预算超支 1.96×」「prefetch 用旧 obs 0/24」两个否定，锁定 prefix 为靶子；G5 复现证明可压到 128.6 ms 但量化掉 task1；最终落在调度层的无损点。
**分析**：这条链的关键是**每个否定都收窄了下一条路**——若不做 prefetch 墙实验，就会误以为 replan=10 已解决；若不做校准对照，就会误把掉点归因于校准集。

---

## 3. 结果

### 3.1 基线解剖：延迟花在哪

| 组件 | 耗时 | 占 L1(10) | 性质 |
|---|---|---|---|
| prefix（SigLIP 图像编码 + Gemma-2B prefill，跑 1 次） | **368 ms** | **71%** | 其中 SigLIP ~100 ms、prefill ~210 ms、其余为预处理/噪声/循环开销 |
| action expert（Gemma-300M 去噪 ×10） | 14.7 ms/步（共 147 ms） | 29% | memory-bound |
| **L1（naive JAX BF16，boosted）** | **487.7 ms** | — | num_steps=1 时 383 ms（prefix 地板） |

**表 1 · 设备 roofline（实测峰值：bf16 29.2 TFLOPS / int8 40.0 TOPS / 152.1 GB/s，脊点 192 FLOP/B）**

| 相位 | 算术强度 AI | 瓶颈 | roof 下限 | 实测 | 利用率 | weight-only INT4 |
|---|---|---|---|---|---|---|
| SigLIP（3 视角） | 266 | **compute** | 22.7 ms | 99.2 ms | 22.9% | 零收益 |
| Gemma-2B prefill | **998** | **compute** | 136.3 ms | 213.6 ms | 63.8% | 零收益 |
| action expert（1 步） | 9 | memory | 5.7 ms | 16.5 ms | 34.8% | roof 4× |

![图 2](assets/fig2_roofline.png)

**图 2 · 各相位 roofline 下限 vs 实测（Orin，bf16，单次推理）**
**横轴**：三个相位（括号内为算术强度 AI）；**纵轴**：耗时（ms）。
**结果**：SigLIP 实测 99.2 ms（roof 22.7，利用率 23%）；prefill 213.6 ms（roof 136.3，64%）；expert 单步 16.5 ms（roof 5.7，35%）。prefix 两段 AI 分别 266/998，均远高于脊点 192。
**分析**：prefix 是 **compute-bound** ⇒ weight-only 量化（只省访存）对它零收益；能挪动 prefix 的只有提高算力利用率的手段（W8A8 的 int8 算力乘数 1.37×）。SigLIP 利用率仅 23% 的直接原因是薄 GEMM（968×2048×2048 形状只测到 6.1 TFLOPS、不触发 DVFS boost）。

### 3.2 复现：把 487.7 ms 压到 128.6 ms

| 配置 | p50（连续运行） | Hz | 相对 naive |
|---|---|---|---|
| naive JAX BF16（本项目） | 487.7 ms | 2.05 | 1.00× |
| FlashRT BF16（kernel 融合 + CUDA graph） | **178.8 ms** | 5.59 | 2.73× |
| **FlashRT INT8 W8A8（cache_frames=1）** | **128.6 ms** | **7.77** | **3.79×** |

**预测对账**：roofline 预测 W8A8 的算力乘数为 **1.37×**；实测 INT8/BF16 = 178.8/128.6 = **1.39×**（偏差 1.5%）。倍数以 487.7 ms 基线计算；呈现页为排版把基线取整到 ~490 ms（故那里写 2.74×/3.81×），二者同源。断言等级：**预测被实测确认**（同一实现内比较，排除了实现差异）。

**延迟口径三层（重要）**：L1 随 GPU 空闲时长变化，报告时须区分：

| 口径 | 含义 | BF16 replan=5 | 来源 |
|---|---|---|---|
| **① bench 连续** | 背靠背调用，GPU 保持 boost | **178.8 ms** | bench_pi05 |
| **② 稳态闭环** | 真实控制环（每 250 ms 一次推理），间隙足够短以维持 boost | **220–229 ms**（物理机直调 197 ms） | 固定 obs 走 websocket，250 ms 间隙 ×40，三次进程复测 |
| **③ 保活闭环** | 评估中集间静默期用哑推理保活 | **207 ms** | `KEEPALIVE=1` 全量 100 轮复跑（99/100） |
| ④ 含集间静默（评估伪影） | LIBERO 每集 reset 静默 2–3 s → 首查 404–407 ms（实测 min 399），摊薄进均值 | 274 ms | 常规闭环日志 |

DVFS 单独复验（同一 pipe 固定输入、推理间插 sleep、两轮独立一致）：

| 配置 | 无间隙 | 150 ms 间隙 | 250 ms 间隙（r=5） | 500 ms 间隙（r=10） |
|---|---|---|---|---|
| INT8 | 129.1 | 145.9 | 170.4 | 183.8 |
| BF16 | 180.1 | 191.4 | 197.4 | 230.9 |

> **定位实验（2026-11-24）**：固定 obs 走 websocket、250 ms 间隙 → 物理机会话侧 server L1 p50 = 220.6/223.1/228.9（三次独立进程），旋转 obs 同值（内容无关）；3 s 静默后首查 404.5 ms；静默期插入哑推理后查询回到 206.9 ms。⇒ ① 闭环 274 ms 的膨胀是**评估伪影**（集间静默），不是稳态性能；② server 路径比本地直调稳定高 ~17–30 ms，其中 ~8 ms 是跨进程 autotune 选核波动（INT8 上已见跨进程不确定性），残余未定位、收益有限。

**口径披露（重要）**：2.73× 的工程差距里有一部分**不是 kernel 优化**——naive JAX 按模型默认喂 3 个视角槽（LIBERO 只提供 2 个真实视角，第 3 槽为零图），FlashRT 配置 `num_views=2` 直接跳过。按实测相位时间推导：少一个视角省 SigLIP ≈33 ms、prefix token 968→712 省 prefill ≈53 ms，合计 ≈86 ms（约占差距 28%）；其余 ≈223 ms 才是融合/CUDA graph 的收益。**该拆分是推导值，未单独实测**。

### 3.2b 官方规模复现（libero_spatial，500 轮）

BF16 + FlashRT（replan=5、seed 7、保活、10 tasks × 50 trials）：**494/500 = 98.8%（CP95 [97.4, 99.6]），L1 207 ms**——**与官方报告的 98.8 完全一致**。失败仅 6 集、分散在 t1/t3/t5/t8/t9（无集中难任务）。⇒ 「复现」从 100 轮校准级升级为**官方规模**；同时它也是实时性结论（207 ms < 250 ms 预算）的同一配置。

### 3.3 闭环前沿（全量 100 轮同口径）

**表 2 · 同口径闭环（libero_spatial；10 tasks × 10 trials = 100 轮/臂；seed 7；230 步上限；保活口径；2026-11-25）**

| 臂 | 成功率（100 轮） | CP95 | server L1 | Fisher vs BF16 | 失败形态 |
|---|---|---|---|---|---|
| **BF16 · replan=5（基线）** | **99/100 = 99%** | [94.6, 100] | 207 ms | — | 1 个超时（task5） |
| **BF16 · replan=10** | **99/100 = 99%** | [94.6, 100] | 207 ms（预算 500 ms） | — | 1 个超时（task9） |
| **cache_frames=2** | **78/100 = 78%** | [68.6, 85.7] | **157 ms** | **p=1.7e-6** | 22 个全超时 |
| **全 INT8 W8A8** | **72/100 = 72%** | [62.1, 80.5] | 147 ms | **p=1.4e-8** | 28 个全超时 |
| **视觉池化 pool=2** | **72/100 = 72%** | [62.1, 80.5] | **135 ms** | **p=1.4e-8** | 28 个全超时 |
| **pool=2 + replan=10** | **77/100 = 77%** | [67.5, 84.8] | 137 ms | **p=8e-7** | 23 个全超时 |

![图 3](assets/fig3_frontier.png)

**图 3 · 延迟-成功率前沿（libero_spatial，seed 7，每臂 100 轮；误差棒 = Wilson 95% CI；点线 = 官方报告 98.8）**
**横轴**：server L1 延迟（ms，闭环保活口径）；**纵轴**：成功率（%；BF16 的 replan=5 与 replan=10 在保活下同值同点）。
**结果**：BF16 的两个调度点同为 **207 ms / 99%**（replan=5 与 replan=10 在保活下 L1 相同）；三个加速臂落在 **135–157 ms / 72–78%**，彼此无差别（p=0.41–0.52），与 BF16 显著分离（p≤1.7e-6）。所有失败均为 230 步超时（策略抓错→卡死）。
**多 seed 复核（libero_spatial，各 100 轮）**：

| seed | BF16 | cache_frames=2 | 差距 |
|---|---|---|---|
| 7 | 99% | 78% | −21 pp |
| 8 | 97% | 71% | −26 pp |
| 9 | 100% | 72% | −28 pp |

⇒ 加速代价 **−21~−28 pp，方向与量级跨 seed 稳定**；BF16 基线在 97–100% 波动（seed 噪声），但不改变「两层前沿」结论。

**分析**：前沿呈清晰的**两层结构**——保精度的 207 ms/99% 与加速的 135–157 ms/72–78%，中间没有可达点。加速的代价与手段无关（缓存/量化/池化的成功率彼此不可区分），说明它是「视觉信息变粗或变旧」的共同瓶颈，而非某一种实现的缺陷。

**跨套件复核（libero_10，官方报告 92.4；同协议 100 轮、seed 7）**：

| 臂 | 成功率 | CP95 | L1 |
|---|---|---|---|
| BF16（基线） | **94/100 = 94%** | [87.4, 97.8] | 206 ms |
| cache_frames=2 | **67/100 = 67%** | [56.9, 76.1] | 136 ms |
| 全 INT8 W8A8 | **68/100 = 68%** | [57.9, 77.0] | 146 ms |

⇒ 两个加速臂分别 **−27 pp / −26 pp（Fisher p=1.6e-6 / 3.2e-6）**，与 spatial 的 −21~−27 pp 同量级 ⇒ **加速的精度代价跨套件普适，不是 spatial 特有**。失败全部为超时（抓错动作后卡死）。注：INT8 首次尝试两次被同事手动重启中断（非硬件故障），第三次完整跑完；作废数据归档为 `*_ABORTED_serverdied.jsonl`。

### 3.4 负结果 I：INT8 的精度损失与校准无关

**表 3 · 校准/模块消融（task1 真实 60 帧，固定噪声，10×32 raw action 余弦 vs BF16）**

| 实验 | 结果 |
|---|---|
| 换校准帧（第 0 vs 第 55 帧） | max\|Δ\|=2.17；与「同校准帧换进程重跑」的差异（max\|Δ\|=2.07）**同量级** |
| 校准量 24 帧 vs 190 帧（encoder-only 模式，多帧校准路径） | **逐位相同**（cos 1.00000，max\|Δ\|=0） |
| 单帧 vs 190 帧 | max\|Δ\|=0.0078，cos 1.00000 |
| BF16 bench | 180.5 ms，cos=1.0 |
| 仅 encoder INT8 | 147.3 ms，cos **0.951**（min 0.584） |
| 全 INT8 | 130.1 ms，cos **0.930**（min 0.592） |
| 采样噪声基线（同帧换噪声种子） | cos 0.985–0.998 |

**机制（源码核实）**：FlashRT 的 INT8 激活量化使用**运行时动态 per-row scale**；`calibrate()` 对全 INT8 路径**只取第一帧**；多帧校准只把 amax 汇总写进 `fp8_act_scales`（FP8 专用），INT8 不读。视觉/encoder 的**静态** INT8 被默认禁用——源码注释记录静态视觉 INT8 会把 cosine 打到 0.282。

**运行间不确定性**：同一校准帧两次运行可逐位相同，第三次又不同（max\|Δ\|≈2.07，疑 autotune 选核）。⇒ 任何 INT8 单次小样本对比都不可靠，本报告结论基于多轮重复的方向一致性。

### 3.5 负结果 II：视觉缓存与门控

**表 4 · stale prefix 的动作漂移（2 集真实轨迹，BF16，固定噪声；decode-only 复用锚点 encoder K/V）**

| 陈旧帧数 s | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| 动作余弦（task0 / task1） | 0.963 / 0.978 | 0.920 / 0.958 | 0.863 / 0.925 | 0.760 / 0.858 | 0.434 / 0.676 |

- **省多少**：decode-only 50.1 ms vs 全量 179.6 ms（**省 72%**，恰为 prefix 占比）。
- **代价**：自然采样噪声只有 0.99——**s≥2 已实质超出噪声**。sync replan=5 下 cache_frames=2 的每次缓存查询相当于 **5 帧陈旧**（s=5：task0 cos≈0.76、task1 ≈0.86），这解释了 §3.3 中 75% 的成功率（task1 受损更重、task0 仍 8/10）。
- **门控信号**：整帧像素 MAD 与余弦的 Spearman 为 −0.79/−0.76（强单调），但**等复用率下不优于盲目轮换**（task0：门控 36% 复用 cos 0.949 vs 盲目 s=1、50% 复用 cos 0.963）。**wrist 视角**（腕部近景）MAD<1 时复用**严格无损**（cos=1.000，p10 也是 1.000），但只覆盖 9–10% 的步。
- **结论**：整帧像素是**低精度排序信号**、被静态背景稀释；腕部近景是高精度「必须刷新」信号。但整体上缓存只能做占空比优化，**不改变 §3.3 的前沿形状**。

### 3.6 视觉侧旋钮：池化可用、截断层数不可用

FlashRT 暴露两个训练-free 的视觉旋钮：`vision_num_layers`（1–27 截断）与 `vision_pool_factor`（图像 token 池化）。task1 60 帧、固定噪声的动作余弦对拍（基准 L27/P1）：

| 配置 | bench p50 | 动作余弦 mean / min | 判断 |
|---|---|---|---|
| L27 P1（基准） | 180.5 ms | 1.0 | — |
| L13 P1 | 166.4 ms | 0.865 / 0.18 | ✗ 死路 |
| **L27 P2** | **116.6 ms** | **0.971 / 0.84** | 候选 |
| L13 P2 | 99.6 ms | 0.690 / −0.50 | ✗ 死路 |

闭环验证（全量 100 轮、replan=5、保活口径）：**L27 P2 = 135 ms / 72%（72/100，CP95 [62.1, 80.5]，p=1.4e-8）**；20 轮筛查曾给出 80%（16/20），全量后回落——小样本乐观偏差的实例。**pool=2 + replan=10 = 137 ms / 77%**（p=8e-7，相对 r5 的 72% 不显著，p=0.52）。池化的掉点分布在 9/10 个任务（含 task0 掉 1 集），属「语义变粗」的全局损失，而非量化/缓存的局部刀锋效应。⚠️ P2 不是训练配置（prefix 968 = 3×256 + 200 对应无池化），属近似加速。

### 3.7 保精度的实时点

**两个无损实时点**：
- **BF16 + replan=5（官方协议）+ 保持 GPU 热**：稳态 L1 **207 ms**（全量 100 轮 99/100；物理机 250 ms 间隙下 220–229 ms）< 250 ms 预算 ⇒ 占空比 **83%**。此前报告的 274 ms 含 LIBERO 集间静默伪影（静默后首查 ~405 ms）。
- **BF16 + replan=10**（保守操作点）：保活下 L1 **207 ms**（无保活 282 ms）、预算 500 ms ⇒ 占空比 41%/56%；闭环 **99/100**。同一配置在 naive JAX 下是 587 ms/117%——**仅靠 kernel 融合 + CUDA graph（闭环 2.1×）就足以把 replan=10 从不可行变为可行**。

⇒ **结论：在官方 replan=5 协议下，BF16 也能做到「实时 × 100% 成功」，前提是 GPU 在两次推理间不掉出 boost——这由部署侧保证（连续控制本身即满足 250 ms 间隙；长时间空闲后首查 ~0.4 s，可用保活或锁频消除）。**

---

## 4. 讨论

**为什么是这种前沿？** 三个机制叠加：① prefix 占 71% 且 compute-bound ⇒ 只有 int8 算力乘数（1.37×）或更高利用率能压它；② INT8 的误差在闭环中累积，对「抓取相位敏感」的任务（task1）近刀锋敏感，而对粗定位任务（task0）几乎无影响；③ 缓存复用跳过视觉编码，等价于给策略喂旧图，在每 5 步重规划的同步环里旧 5 帧已超出噪声容限。

**与已有工作的关系**：VLA-Cache（NeurIPS'25）与 Gated VLA-Cache 已发表「自适应视觉 KV 缓存 + 门控」，其门控依赖离散 action token 的 logit margin（autoregressive VLA）；π0.5 是 flow-matching、无 logit，且我们的实测显示整帧像素门控在 LIBERO 上不优于盲目轮换——与本报告一致的经验是：**运动量类门控信号存在盲区**（Gated VLA-Cache 亦然）。RTC（PI）解决的是 async prefetch 的 obs 陈旧，对应我们 G3 实测的 0/24；PhyAI 的 control-time roofline 与本报告的 `T_infer ≤ H/f` 判据同构。

**能用来干什么？** 给边缘 VLA 部署一个明确的操作点选择法：先算预算 `H/f`，再查前沿（本芯片：**207 ms/99%** 与 **135–157 ms/72–78%**），决定是否值得用精度换延迟；若必须保精度，调 `replan` 与工程优化比调量化/缓存更安全（两者都会把成功率打到 72–78%）。

**诚实的边界**：
- 纯仿真（LIBERO spatial）、单 seed；**评测规模**：各臂 100 轮（10 tasks×10，官方 500 轮/套件的 1/5，CP95 ±5–10 pp），属校准级而非论文级全量；成功率结论不外推到真机或更难套件（libero_10 等）。
- 「实时」是预算算术 + 墙钟测量，未做真机控制验证。
- FlashRT 与 naive 的比较混有「2 视角 vs 3 视角」的配置差（§3.2），已按推导拆分但未单独实测。
- INT8 存在跨进程不确定性；本报告的 INT8 结论依赖多轮一致性而非单次实验。
- 「INT8 无损」（FlashRT 公布值 cosine 1.000）是**单步数值近似**；本报告用闭环成功率证明**数值无损 ≠ 任务无损**。

---

## 5. 可复现性

| 产物 | 路径 |
|---|---|
| 全量闭环日志（六臂 × 100 轮） | `results/g5_flashrt/closedloop_fullsuite_{bf16,bf16_r10,cache2,int8,pool2,pool2_r10}.jsonl`（+ 同名 .log） |
| 早期 20 轮筛查日志 | `results/g5_flashrt/closedloop_*_n10.jsonl` |
| bench 日志（INT8 / BF16） | `results/g5_flashrt/bench_*.log` |
| DVFS 间隙复验 | `results/g5_flashrt/dvfs_gap_int8_bf16.log` |
| INT8 校准/消融对拍（动作矩阵） | `results/g5_flashrt/acts/*.npy` |
| 缓存漂移与门控数据 | `results/g5_flashrt/staleness_div_task{0,1}.jsonl` |
| 复现脚本 | `scripts/orin/{int8_calib_ab.py, staleness_divergence.py, dvfs_gap_test.py, noise_baseline.py}`、`scripts/sim/{gate_signals.py, analyze_frames.py}` |
| roofline 原始数据 | `results/g4_roofline/roofline_clean_run_2026-11-13.txt` |

示例命令（推理机）：

```bash
# bench：INT8 无损路径
FVK_PI05_RTX_FORCE_INT8=1 FLASH_RT_PALIGEMMA_TOKENIZER=/openpi_cache/big_vision/paligemma_tokenizer.model \
  python3 examples/orin/bench_pi05.py --checkpoint <pi05_libero_pytorch> --preset lossless --warmup 8 --reps 15

# 闭环：BF16 server + LIBERO eval（仿真机侧）
python3 eval_libero_bridge.py --host <orin> --port 8000 --max_tasks 2 \
  --num_trials_per_task 10 --replan_steps 5 --seed 7 --results_out cc.jsonl
```

## 6. 参考文献

- FlashRT（Orin/Thor 部署指南与 kernel 实现）https://github.com/flashrt-project/FlashRT
- openpi（π0.5 参考实现）https://github.com/Physical-Intelligence/openpi
- VLA-Cache（NeurIPS 2025）https://arxiv.org/abs/2502.02175 ；Gated VLA-Cache https://arxiv.org/abs/2608.10824
- RTC（Real-Time Chunking）https://arxiv.org/abs/2506.07339 ；PhyAI control-time roofline https://arxiv.org/abs/2608.03682
- LIBERO benchmark https://libero-project.github.io/
