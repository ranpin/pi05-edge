# π0.5 在 Jetson Orin 上的部署与实时性解剖

> **呈现主页面**。方法与可复现细节见 [METHODOLOGY.md](METHODOLOGY.md)，全流程踩坑见 [PROBLEMS.md](PROBLEMS.md)。
>
> **状态**：G1 / G2 / G3 / G4 / **G5 均已完成并有实测数据**；**G5：FlashRT 复现（INT8 128.6 ms / BF16 178.8 ms bench，INT8/BF16=1.39×≈roofline 1.37×）+ 官方规模复现（spatial 500 轮 494/500 = 98.8%，与官方一致）+ 100 轮闭环前沿（BF16 99%/207 ms；cache=2 78%/157 ms；全 INT8 72%/147 ms；池化 72%/135 ms；p≤1.7e-6）+ 跨套件（libero_10 94%→67–68%）与多 seed（−21~−28 pp 稳定）+ 保精度实时点（replan=5 与 replan=10 均 99%）+ INT8 精度归因（校准数据不是杠杆）**。本页只写**已实测**或**已从源码核实**的内容；推导值与未测项均显式标注。

## 摘要

本项目把 Physical Intelligence 的 **π0.5**（[openpi](https://github.com/Physical-Intelligence/openpi)，`pi05_libero` 配置）用 jetson-containers 在 **Jetson AGX Orin**（JetPack 6.2 / CUDA 12.6 / sm_87）上**从源码现场构建**成自包含容器并跑通推理，回答一个问题：**一个主流 VLA 在边缘芯片上到底能不能进实时控制环，瓶颈在哪、能靠什么手段挪动。**

头条结果（实测）：π0.5 在 Orin 上的纯推理延迟 **L1 = 487.7 ms（2.05 Hz）**，输出 action chunk 形状 `(10, 7)`。结合从 openpi / LIBERO 源码核实的官方评测协议——**控制频率 20 Hz、每 5 步重规划（`replan_steps=5`）**——可算出每次策略查询只有 **250 ms** 的机器人时间预算，而实测推理要 ~490 ms，**超支 1.96×**，真机上只能产出 ~10.2 Hz 的动作流。

但 `replan_steps` 这个**纯编排旋钮**（零模型改动、零重训）调到 10 后，G3 闭环实测却推翻了「实时可行」的乐观推算：**L1 不是常数**——由 GPU DVFS 主导，同步闭环里 GPU 在两次推理间空转掉频，L1 从背靠背 ~504 ms 升到 ~587 ms ⇒ replan=10 同步占空比 **117% 超支**；只有 async prefetch 让 GPU 持续忙才拉回 ~101%（贴边）。**而 prefetch 又撞上第二堵墙**：推理 ~504 ms ≈ 一个 chunk 执行时间 500 ms，prefetch 必须提前 1 整 chunk 用旧 obs 推理 ⇒ obs 陈旧毁掉成功率（实测 sync replan=10 = 24/24 vs prefetch replan=10 = 0/24，两者 95% CI 互不重叠）。**⇒ Orin 上 π0.5「20 Hz 实时」与「准确」不可兼得**，出路只有更快推理或更低控制频率。**G4 延迟分解进一步定位了「更快推理」的靶子**：504 ms 里 **prefix（SigLIP 图像编码 + Gemma 2B prefill）占 71%（368 ms）、flow-matching action expert 只占 29%（14.7 ms/去噪步）**——把 num_steps 从 10 减到 1 也只到 383 ms（prefix 是地板），**要压到 <250 ms 必须动 prefix（G5 TRT/量化），减 num_steps 必要但不充分**。**G4 quality 轴闭环实测坐实了另一半**：libero_spatial 上 num_steps 从 10→5→1 减，成功率 99%/100%/98%——**n=100 下三档 95% CI 高度重叠、无可测损失**（与近 rectified flow 一致；但 CI 宽 5–7 pp，排除不了几个 pp 差异，「减步精确免费」不成立），且 num_steps=1 仍 383 ms 跨不过 250 ms 预算，**prefix 地板才是那堵墙不可动的根**。**G4 roofline 进一步给出机理判定**：prefix 两段（SigLIP AI=266、Gemma 2B prefill AI=998）的算术强度都远高于 Orin 实测脊点（192 FLOP/B），**都是 compute-bound**——而 weight-only 量化只省访存不省算力，**对 prefix 零收益**（INT4 下 prefill roof 纹丝不动），只有 memory-bound 的 expert step（AI=9）能拿 4×。这把「压 prefix」从方向变成带判据的命题：**weight-only INT4 已被实测排除，能挪动 prefix 的只有 W8A8/TRT（幅度有限、带精度与导出双重风险），G5 因此重定位为带预注册 kill 判据的可行性探针**。同时，LIBERO 官方 eval 循环**没有任何实时 pacing**，因此 **benchmark 成功率与推理延迟是两条独立的轴**——「复现官方成功率」与「实时可行性」必须分开报告，不能混成一个 Hz 数字。

**诚实定位**：不训练、不微调（微调在后期 Kaggle 阶段，且必须服务部署主线）；纯仿真、无真机；主交付物 = **Orin 性能解剖 + action-chunk 调度层**，TRT / 量化是加分项。

## 实验逻辑链

| 轮次 | 问题 | 实验 | 结论 | 逼出的下一个问题 |
|---|---|---|---|---|
| P0 | Orin 上有现成 openpi 镜像吗？ | jetson-containers 构建 | 无预构建镜像，须现场 build 29 包链 | 构建能否跑通 |
| G1 | LIBERO 仿真端能否在 8 GB 消费卡上跑？ | 仿真机建 env + 离屏渲染 | ✅ 跑通（osmesa、pin 死老依赖栈） | 策略端能否上 Orin |
| G2 | π0.5 能否在 Orin 容器内推理？多快？ | 自包含容器 + L1 测量（N=20） | ✅ **L1 = 487.7 ms / 2.05 Hz** | 这个速度够不够进控制环 |
| 协议核实 | 官方 eval 究竟怎么调用策略？ | 读 openpi / LIBERO 源码 | **20 Hz 控制、`replan_steps=5`、同步阻塞、无实时 pacing** | 250 ms 预算 vs 490 ms 推理怎么办 |
| G3 | 跨机桥接闭环能否跑通？ | 仿真机 client + Orin server，1 task×2 ep | ✅ **冒烟 2/2 成功**、L2−L1 网络开销仅 ~7 ms | 全量 500 ep 成功率 vs 官方 98.8 |
| DVFS 核实 | 闭环 L1（587ms）为何高于 G2 in-process（490ms）？ | 变调用间隔复测 + 直接采 GPU 频率 | **GPU DVFS**：空闲 306MHz↔boost 1300MHz；L1 随间隔 504→569ms | 同步闭环该用 throttled L1 |
| Top2 prefetch | async prefetch 能救回实时性吗？ | sync vs prefetch 各 24 ep 对照（同 task/seed，n=6 试点→n=24 复核） | **prefetch 墙**：obs 陈旧 1 chunk ⇒ 0/24 失败（sync 24/24）；实时与准确不可兼得。95% CI 互不重叠（prefetch [0,14.2] vs sync [85.8,100]） | 出路=更快推理（G4/G5） |
| G4 | 延迟花在哪？ | num_steps 扫描（in-process，每值 N=15）+ 延迟分解 | ✅ **prefix（SigLIP+Gemma2B）368ms=71% vs action expert 14.7ms/步=29%**，线性度完美（implied per_step 14.6-14.8） | num_steps→1 也只到 383ms（prefix 是地板）⇒ 破墙须压 prefix |
| G4 quality 轴 | 减 num_steps 会伤成功率吗？ | 闭环 num_steps=10/5/1 各 100 ep（replan=5、sync、seed 7） | ✅ **99/100/98%，三档 95% CI 高度重叠 ⇒ n=100 下无可测损失**（与 rectified flow 一致；CI 宽 5–7pp 排除不了几个 pp 差异）；throttled L1 585→517→458 交叉验证分解 | 地板 383ms 仍 >250ms 预算 ⇒ prefix 是墙根 |
| G4 roofline | prefix 是算力还是访存瓶颈？量化挪得动吗？ | 实测设备峰值 + 逐相位 FLOPs/访存 → roofline（表 6） | ✅ **prefix 两段均 compute-bound**（AI 266/998 ≫ 脊点 192）⇒ **weight-only INT4 零收益**；仅 memory-bound expert step（AI 9）拿 4× | 能挪 prefix 的只有 W8A8/TRT ⇒ G5 重定位为带 kill 判据的可行性探针 |
| G5-A 复现 | W8A8 在真机能拿多少？ | FlashRT INT8 在 Orin 复现（bench + 闭环） | ✅ **INT8 128.6 ms / BF16 178.8 ms（bench 连续）**；INT8/BF16=1.39× ≈ roofline 预测 1.37×（预测力验证） | 更快了，精度还准吗？ |
| G5-B 精度 | INT8 掉精度是校准问题吗？ | 源码核实 + 校准帧/校准量对拍（1/24/190 帧）+ 模块消融 | ✅ **校准不是杠杆**：全 INT8 只取首帧、激活量化运行时动态；24 帧=190 帧输出逐位相同；损失=固有量化误差（cos 0.930；encoder/decoder 各半） | 哪种配置能两全？ |
| G5-C 前沿 | 缓存/量化能否「省时且不掉点」？ | 六臂闭环同口径（各 100 轮，10 tasks×10 trials，replan=5，seed 7） | ❌ **无无损加速配置**：BF16 99%/207 ms；cache=2 78%/157 ms；全 INT8 72%/147 ms；池化 72%/135 ms（均 p≤1.7e-6） | 保精度调速改为调度层（replan）与工程优化（见讨论） |

> **地图 1（结构图 + 模块级资源账）**：模块级实测数据已随 G4 roofline 产出——逐相位 FLOPs / 访存 / 算力-访存瓶颈判定见下文**表 6**。结构图非必需交付，不预先画。

## 核心结果

### 表 1 · G2 L1 纯推理延迟（π0.5 `pi05_libero`，Jetson AGX Orin，自包含容器）

口径：**L1 = Orin 本地单次策略推理墙钟，in-process，不含任何网络往返**。N=20，3 次 warmup 吸收 JIT。

| 指标 | run #1 | run #2 | 首轮基线（11:08） |
|---|---|---|---|
| mean (ms) | **487.7** | 494.3 | 500.3 |
| median (ms) | 487.7 | 494.3 | 500.7 |
| min (ms) | 482.3 | 489.1 | 489.0 |
| max (ms) | 494.9 | 498.2 | 504.9 |
| std (ms) | 4.2 | 2.3 | 3.4 |
| 吞吐 (Hz) | **2.05** | 2.02 | 2.00 |
| per-action = mean/10 (ms) | 48.8 | 49.4 | 50.0 |
| 模型加载 (s) | 9.5 | 8.4 | 28.9 |
| warmup 0（含 JIT）(s) | ~9.3 | ~9.2 | 10.1 |
| action chunk | (10, 7) float64 | (10, 7) float64 | (10, 7) |
| jax 设备 | CudaDevice(id=0) | CudaDevice(id=0) | CudaDevice(id=0) |

**结果**：三轮（含重启前基线）mean 落在 487.7–500.3 ms 区间，两轮重启后复跑彼此只差 6.6 ms（1.3%），std 2.3–4.2 ms。
**分析**：软件栈完全一致（同一镜像、同一 checkpoint），差异属运行间噪声；重启后略快 ~2% 与「重启清掉了此前连串 GPU core dump 累积的 nvgpu 驱动劣化」一致（推断，非证明）。加载时间 28.9 s → 8.4–9.5 s 是因为首轮付了冷读/首次初始化成本，后两轮 checkpoint 已常驻 NVMe 缓存（`download+config time = 0.0 s`）——**不影响延迟这个核心指标**。

### 表 2 · 占空比算术（**推导值**，输入 = 实测 L1 + 源码核实的协议参数）

机器人时间预算 = `replan_steps × (1 / control_freq)`；`control_freq = 20 Hz`（源码核实）。**🔴 L1 不是常数**：G3 闭环实测发现它由 GPU DVFS 主导，分两个口径（见表 3）——**boosted L1 ≈ 504 ms**（背靠背 / async prefetch，GPU 持续忙、维持 ~1300 MHz）vs **throttled L1 ≈ 587 ms**（同步闭环，GPU 在两次推理间空转、时钟掉到 306 MHz 地板）。

| 配置 | 预算 | 用哪个 L1 | 占空比 | 20 Hz 实时可行？ |
|---|---|---|---|---|
| **官方 `replan_steps=5`（同步）** | 250 ms | throttled 587 | **235%** | ❌ 远超 |
| `replan_steps=10`（同步） | 500 ms | throttled 587 | **117%** | ❌ 超支 |
| `replan_steps=10` + **async prefetch** | 500 ms | boosted 504 | **~101%** | ⚠️ 贴边、勉强 |
| `replan_steps=5` + async prefetch | 250 ms | boosted 504 | 202% | ❌ 仍远超 |

**结果**：官方默认（replan=5）无论同步异步都远超预算（200%+）。`replan_steps=10` 把预算抬到 500 ms，但**同步闭环下 DVFS 把 L1 拖到 587 ms ⇒ 117% 仍不可行**；只有叠加 **async prefetch** 让 GPU 持续忙、维持 boost（L1 回到 ~504 ms）才拉回 ~**101%（贴边勉强）**。
**分析**：这给 async prefetch 一个**双重收益**——不只是「把推理藏进执行」，更是「让 GPU 不空转、避开 ~16% 的 DVFS 降频罚」。`replan_steps` 与 prefetch 都是**纯编排旋钮**（零模型改动），却直接决定 Orin 上能否贴住 20 Hz。**但 prefetch 有代价——obs 陈旧会毁掉成功率，见表 3。**

### 表 3 · G3 闭环实测：桥接、DVFS、prefetch 墙（2026-11-02）

**桥接形态**：仿真机（LIBERO sim client）→ websocket → Orin（`serve_policy.py --env LIBERO` server）。冒烟 `libero_spatial` task0 × 2 ep：**2/2 成功**、action_chunk (10,7)、**L2 − L1 ≈ 7 ms**（网络+序列化开销可忽略）⇒ 跨机桥接成立、不污染延迟口径。

**DVFS 实测**（`probe_server_latency.py`，换独立变量「调用间隔」+ 直接采 GPU 频率）：

| 调用间隔 gap | server L1 | GPU 行为 |
|---|---|---|
| 0（背靠背） | **504 ms** | 维持 boost ~1300 MHz |
| 0.3 s | 527 ms | 间歇掉频 |
| 0.6 s | 558 ms | ↓ |
| 1.0 s | **569 ms** | 趋平台 |
| 闭环（osmesa 慢渲染，间隔更大） | 587 ms | 平台 + 噪声 |

gap=1.0 探针期间并发采 GPU `cur_freq`（80 样本）：**17 @ 306 MHz（空闲地板）+ 24 @ 1300.5 MHz（boost）+ 中间爬坡**；devfreq 范围 306↔1300.5 MHz（**4.25×**）⇒ **直接观测到时钟双峰振荡**，坐实 L1 差异根因是 GPU DVFS（非 warmup、非网络、非挂死）。

**🔴 prefetch 墙**（同 task / seed / 初始状态，唯一变量 = sync vs prefetch；n=6 试点 2026-11-02 → **n=24 复核 2026-11-13**：task 0 × 24 trials、replan=10、seed 7）：

| 配置 | 成功率 | 95% CI（Clopper-Pearson） | 步数 | server_L1（throttled） |
|---|---|---|---|---|
| sync replan=10（新鲜 obs） | **24/24 = 100%** | [85.8, 100] | 82-151 步完成 | 581-602 ms |
| prefetch replan=10（陈旧 obs） | **0/24 = 0%** | [0, 14.2] | 全跑满 230 步失败 | ~582 ms |

**统计功效（n=6 → n=24）**：原 n=6（sync 6/6、prefetch 0/6）CI 过宽——0/6 上界高达 45.9%，排除不了「prefetch 能成功到 46%」、会被打成 anecdote；**补到 n=24 后 prefetch 上界收窄到 14.2%、sync 下界抬到 85.8%，两 CI 互不重叠** ⇒ 现可断言「prefetch 成功率 <14%（95% CI）vs sync >86%」，墙结论从 anecdote 升级为有统计支撑（要进一步钉到几个 pp 需 n≥100，但方向与量级已定）。原始数据入库 `results/g3_prefetch/`（n=6 + n=24 各两模式共 4 份 JSONL）。

**机制**：π0.5 在 Orin 上**推理 ~504 ms ≈ replan=10 一个 chunk 的执行时间 500 ms**（10×50ms@20Hz），这是 async prefetch 的最坏情形——为让下一 chunk 及时就绪，必须在当前 chunk 一开始就用「那时的 obs」推理 ⇒ 每个 chunk 陈旧整整 1 chunk（头两 chunk 还因机器人未动而重复）⇒ 机器人重复/错位执行、过冲、失败。**⇒ 延迟-新鲜度根本权衡：Orin 上 π0.5 要么 sync（新鲜 obs、准确，但机器人等待 + DVFS 降频、有效 ~9-10 Hz 非实时）要么 prefetch（实时可行但 obs 陈旧、成功率崩）——「20 Hz 实时」与「准确」二者不可兼得。** 出路只有**更快推理**（G4/G5 把 504 ms 压到 <250 ms，则 replan=5+prefetch 陈旧 <0.5 chunk 或可兼得）或**更低控制频率**。

### 表 4 · G4 延迟分解：num_steps 扫描（π0.5 `pi05_libero`，Orin，in-process，boosted，每值 N=15）

`sample_actions`（`pi0.py:217`）分两段：**prefix 跑 1 次**（`embed_prefix` + PaliGemma.llm prefill = SigLIP 图像编码 + Gemma 2B，填 KV cache）+ **去噪循环跑 num_steps 次**（PaliGemma.llm 在 suffix 上 = Gemma 300M action expert，沿 flow-matching ODE 从 t=1 积分到 t=0）。故 `L(N) = prefix + N × per_step`。num_steps 是 `sample_actions` 的关键字参数（默认 10），经 `policy._sample_kwargs` 注入（`policy.py:82,94`），无需改源码；它是 JIT 静态整数，每个值重编译，故每值先 warmup 再计时。

| num_steps | L(N) mean (ms) | median | min | std | Hz |
|---|---|---|---|---|---|
| **10（默认）** | **515.2** | 515.4 | 513.0 | 0.9 | 1.94 |
| 5 | 441.4 | 441.4 | 439.8 | 0.7 | 2.27 |
| 3 | 412.4 | 412.4 | 410.8 | 0.9 | 2.42 |
| 2 | 397.2 | 397.2 | 396.3 | 0.4 | 2.52 |
| 1 | 382.7 | 382.5 | 381.7 | 0.7 | 2.61 |

**分解**：
- **per denoising step（Gemma 300M action expert）= (L10−L1)/9 = 14.7 ms**
- **prefix（SigLIP + Gemma 2B prefill，1 次）= L1 − per_step = 368.0 ms = 71% of L10**
- action expert @ num_steps=10 = 10 × 14.7 = 147.2 ms = **29% of L10**
- **线性度检查**：implied per_step = (L(N)−prefix)/N 在 N=1/2/3/5/10 全落在 **14.6–14.8 ms**（完美线性）⇒ 分解可信
- **prefix 再拆一层**（`g4_prefix_profile.py`，各阶段单独 JIT 计时）：**SigLIP 图像编码（2 图）~100 ms（占 prefix 模型计算 32%）+ Gemma 2B prefill ~210 ms（68%）**，preprocess_observation 仅 ~4 ms ⇒ **prefix 内部由 Gemma 2B prefill 主导（占整次推理 41%），不是 SigLIP**。整次推理（515 ms）全分解 = Gemma 2B prefill 41% + action expert 29% + SigLIP 19% + preprocess/噪声/loop 控制/测量残差 11%。对 368 ms prefix 有 **~54 ms 残差** = 噪声生成 + while_loop 控制 + 「单独 JIT 各阶段 vs sample_actions 整体融合 JIT」的测量口径差（非模型前向，如实标注）。

**结果**：延迟被 **backbone prefix 主导（71%）**，flow-matching action expert 只占 29%。
**分析**：① 减 num_steps 只能砍那 29%——**num_steps=1 也只到 383 ms**（prefix 368 ms 是地板），仍 > replan=5 的 250 ms 预算（超支 1.53×）。② ⇒ **要打破 prefetch 墙（T_infer < 250 ms / obs 陈旧 < 0.5 chunk），必须压 prefix（SigLIP + Gemma 2B），这正是 G5（TRT/量化）的靶子**；减 num_steps 必要但不充分。③ 延迟轴上一个新操作点：**replan=10 + num_steps=5 → 441 ms < 500 ms 预算 → 占空比 88%**（vs num_steps=10 的 103% 超支），但成功率（num_steps=5 够不够）与 prefetch 陈旧度未知，需 quality 轴闭环实测。

⚠️ L(10)=515.2 ms 比 G2 的 487.7 ms 高 ~5%（运行间 DVFS/热态波动，boosted 区间实测 487–515）；分解是 within-run 差值，不受绝对偏移影响，完美线性度佐证其稳健。

### 表 5 · G4 quality 轴：成功率 vs num_steps（闭环，libero_spatial，每值 100 ep，replan_steps=5，sync，seed 7）

与表 4（延迟轴）同一 Pareto 的另一半——**减 num_steps 会不会伤成功率？** server 端用 `serve_policy_numsteps.py` 注入 num_steps（`create_trained_policy` 后设 `policy._sample_kwargs["num_steps"]=N`，无需改 openpi 源码）；client 跑 `eval_libero_bridge.py`（官方协议 `replan_steps=5`、sync、隔离 num_steps 为唯一变量）。

| num_steps | 成功率 | 95% CI（Clopper-Pearson） | misses | server_L1 (throttled) | L2 | boosted L1（表 4） |
|---|---|---|---|---|---|---|
| 10（默认） | 99/100 = 99% | [94.6, 99.97] | task9 ×1 | 585 ms | 593 ms | 515 ms |
| 5 | 100/100 = 100% | [96.4, 100] | 无 | 517 ms | 524 ms | 441 ms |
| 1（地板） | 98/100 = 98% | [93.0, 99.76] | task4 ×1, task7 ×1 | 458 ms | 465 ms | 383 ms |

**结果**：三档全落在 98–100%，95% CI（Clopper-Pearson 精确法）**高度重叠**（[94.6,99.97] / [96.4,100] / [93.0,99.76]），misses 均为**分散的单 ep 噪声**（ns=10 掉 task9、ns=1 掉 task4+7、ns=5 全清，不集中在某难 task）⇒ **n=100 下无可测成功率损失**。⚠️ **统计功效边界**：CI 宽 ~5–7 pp，**排除不了几个 pp 的差异**（如 ns=1 的 98% vs ns=10 的 99% 根本不显著）——故结论须收敛为「**n=100 下无可测损失（限本套件）**」，不可过度声称为「减步精确免费」；要分辨几个 pp 的差异需 n≥500（官方全量口径）。**规模分级**：LIBERO 官方每套件 500 轮（10 tasks × 50 初始状态），本页 100 轮 = 1/5 规模、CI ±5 pp ⇒ 属校准级；G5 前沿各臂 20 轮（2 tasks × 10）⇒ 筛查级（CI ±20 pp）。
**分析**：① 与 π0.5 用（近）**rectified flow** 一致——流路径近似直线，单步 Euler 积分即够，无需多步去噪。② 闭环 throttled L1（585→517→458）与表 4 boosted L1（515→441→383）都随 num_steps 线性下降（每步 ~14.7 ms），**第三次交叉验证延迟分解**（也坐实 server 确实用了所配的 num_steps）。③ **但不改变 prefetch 墙结论**：num_steps=1 boosted 仍 383 ms > 250 ms 预算（replan=5），**prefix 地板 368 ms 是墙的根，破墙须 G5 压 prefix**——减步（n=100 下无可测损失）却到不了 250 ms 以下。
**诚实边界**：单 seed（7）、100 ep（官方 500）、仅 libero_spatial（最易套件，十 task 同质「pick up black bowl + place on plate」）；**更难的套件（如 libero_10 官方 92.4、更灵巧）可能对减步更敏感**，「无可测损失」结论 scope 限 libero_spatial 且受 n=100 的 CI 宽度（5–7 pp）约束，跨套件泛化待测。原始数据入库 `results/g4_quality/`（三份 JSONL，各 100 ep + SUMMARY）。

### 表 6 · G4 roofline：prefix 两段均 compute-bound ⇒ weight-only 量化零收益（2026-11-13 干净单轮）

回答表 4/5 留下的机理问题：**prefix 是算力瓶颈还是访存瓶颈？量化到底挪不挪得动它？** 方法 = 经典 roofline：逐相位算 FLOPs 与访存字节数 → 算术强度 `AI = FLOPs / bytes` → 与**实测**设备脊点比，判 compute-/memory-bound，再算 roof 时间 `max(FLOPs/峰值算力, bytes/峰值带宽)` 与利用率 `roof/实测`。设备峰值全部**实测**（非纸面；sustained 负载 + 逐基准采 GPU 频率，钉在 boost 1300.5 MHz，以吸收 nvpmodel 未锁的影响，见诚实边界）。

**设备可达峰值（实测）**：bf16 **29.2 TFLOPS**（4096³；8192³=27.1、FFN 形 1024×16384×2048=26.2）· int8 **40.0 TOPS = 1.37× bf16**（非理论 2×，XLA int8 路在 Orin 偏弱）· 带宽 **152.1 GB/s** · **脊点 = 192 FLOP/B**。⚠️ 薄 GEMM（968×2048×2048，即 prefix 单层形状）只测得 **6.1 TFLOPS @ 306 MHz**——这类形状不触发 DVFS boost，是 SigLIP 利用率低的直接原因。

| 相位 | FLOPs | bytes | AI | bound | roof | 实测 | 利用率 | 有效算力 |
|---|---|---|---|---|---|---|---|---|
| SigLIP（3 图） | 662 G | 2.49 G | 266 | **COMPUTE** | 22.7 ms | 99.2 ms | 22.9% | 6.7 TF |
| Gemma 2B prefill | 3975 G | 3.98 G | **998** | **COMPUTE** | 136.3 ms | 213.6 ms | 63.8% | 18.6 TF |
| expert step（去噪 1 步） | 7.67 G | 0.87 G | **9** | **MEMORY** | 5.7 ms | 16.5 ms | 34.8% | 0.5 TF |

（相位实测与表 4 的 num_steps 扫描交叉一致：SigLIP 99.2 vs 100.3、G2B prefill 213.6 vs 209.6、expert 16.5 vs 14.7——expert 差 ~2 ms 是「单独 JIT 单步 vs 融合 while_loop 边际步」的口径差，与表 4 的 54 ms 残差同源。）

**量化 what-if（roof 时间，算术推导、非实测量化推理）**：

| 相位 | bf16 roof | INT4 weight-only | W8A8（算力×1.37） |
|---|---|---|---|
| Gemma 2B prefill | 136.3 ms | **136.3 ms（纹丝不动）** | 99.4 ms |
| SigLIP | 22.7 ms | **22.7 ms（不动）** | 16.5 ms |
| expert step | 5.6 ms | **1.4 ms（4×）** | 2.8 ms |

**结果**：① prefix 两段 AI（266 / 998）都 ≫ 脊点 192 ⇒ **都是 compute-bound**。② weight-only 量化只减访存字节、不减 FLOPs，而 compute-bound 相位的 roof 由 `FLOPs/算力` 决定 ⇒ **INT4 weight-only 对 prefix 零收益**（上表 prefill/SigLIP 两行 INT4 列原样不动）；唯一被 INT4 救的是 memory-bound 的 expert step（4×），但它只占 29%、且省下来也撞 prefix 地板。③ 能挪动 prefix 的只有 **W8A8**（靠算力×1.37 把 prefill roof 拉到 99.4 ms）——**这是量化通向 prefix 的唯一通道，且幅度有限**。
**分析（回答「压 Gemma 2B 能否到实时」，replan=5 预算 250 ms）**：① 只做 weight-only INT4——prefill/SigLIP roof 纹丝不动 ⇒ ns=1 仍 ≈370–383 ms ≫ 250 ms，**实测 roofline 已判失败**。② 唯一能挪 prefix 的是 W8A8：prefix 折算 ~228 ms，再叠 ns=1 + INT4 expert + 砍非模型 overhead，全栈激进才勉强压到 **≈235 ms**、贴 250 ms 边线——且带**精度回退**与 **JAX→TRT 导出墙**（Orin sm_87 无 FP8/FP4）双重风险。**⇒ G5 重定位为带预注册 kill 判据的可行性探针**（如「W8A8 后 prefill 实测增益 <5% ⇒ 墙结论」），而非「压 prefix 就能实时」。
**两条免量化的软件优化（roofline 暴露）**：① **SigLIP 三图合批**——现 3 次 batch-1 调用各重读一遍权重（bytes 2.49 G）且薄 GEMM 不 boost，利用率仅 22.9%；合成一次 3-图调用则权重只读一遍、GEMM 变厚 ⇒ 实测应显著向 22.7 ms roof 靠拢（推导，未实测）。② **prompt padding 浪费**——真实 prompt 仅 4 token 却 pad 到 200 槽，**~20% 的 prefill token 是 padding 白算**（软件可去掉，未实测）。
**诚实边界**：相位是**各自单独 JIT**（非 `sample_actions` 融合整体），与表 4 残差同源；nvpmodel 未锁（靠 sustained 基准钉 boost 态）；量化列是 **roof 时间算术**，非真实量化推理实测（G5 才测）。原始日志入库 `results/g4_roofline/roofline_clean_run_2026-11-13.txt`。

### 表 7 · G5：量化与缓存能把延迟压到哪一步，代价是什么（Orin，FlashRT，2026-11-25）

**A. 复现（bench，连续运行口径）**

| 配置 | p50 | Hz | 说明 |
|---|---|---|---|
| naive JAX BF16（G2 基线） | ~490 ms | 2.05 | 本项目原始实现 |
| FlashRT BF16（融合 + CUDA graph） | 178.8 ms | 5.59 | 工程差距 2.74× |
| **FlashRT INT8 W8A8（cache_frames=1）** | **128.6 ms** | **7.77** | INT8/BF16 = **1.39× ≈ roofline 预测 1.37×** |

⇒ **roofline 的预测力被工业实现精确验证**：能挪 prefix 的正是 W8A8。但 bench 是连续运行值；闭环里推理间隙会掉频（DVFS，两轮复现）：250 ms 间隙下 INT8 ~170 ms、BF16 ~197 ms；500 ms 间隙下 184 / 231 ms。

**B0. 官方规模复现**：BF16 + FlashRT、replan=5、seed 7、10 tasks × 50 trials = **500 轮** → **494/500 = 98.8%（CP95 [97.4, 99.6]），L1 207 ms**，**与官方报告的 98.8 完全一致**（失败 6 集分散于 5 个任务）。⇒ 下表 100 轮前沿的基线是它的缩减版，两者口径一致。

**B. 闭环前沿（全量同口径：libero_spatial 10 tasks × 10 trials = 100 轮/臂、seed 7、保活、230 步上限；2026-11-25）**

| 臂 | 成功率（100 轮） | CP95 | server L1 | Fisher vs BF16 | 失败形态 |
|---|---|---|---|---|---|
| **BF16 · replan=5（基线）** | **99/100 = 99%** | [94.6, 100] | 207 ms | — | 1 个 230 步超时（task5） |
| **BF16 · replan=10** | **99/100 = 99%** | [94.6, 100] | 207 ms（预算 500 ms） | — | 1 个超时（task9） |
| **cache_frames=2** | **78/100 = 78%** | [68.6, 85.7] | **157 ms** | **p=1.7e-6** | 22 个全超时 |
| **全 INT8 W8A8** | **72/100 = 72%** | [62.1, 80.5] | 147 ms | **p=1.4e-8** | 28 个全超时 |
| **视觉池化 pool=2** | **72/100 = 72%** | [62.1, 80.5] | **135 ms** | **p=1.4e-8** | 28 个全超时 |
| **pool=2 + replan=10** | **77/100 = 77%** | [67.5, 84.8] | 137 ms | **p=8e-7** | 23 个全超时 |

**结论**：① **保精度实时在官方协议下成立**：BF16 在 replan=5（250 ms 预算）与 replan=10 下均 **99%（100 轮，CI [94.6,100]，与官方 98.8 一致）**、稳态 L1 **207 ms**；前提是 GPU 不掉出 boost（250 ms 间隙本身足够；长空闲后首查 ~405 ms 可用保活/锁频消除）。② **三种加速手段（缓存/量化/视觉池化）全部把成功率打到 72–78%**，彼此无差别（p=0.41–0.52），与 BF16 99% 显著分离（p≤1.7e-6）——**不存在「省时且不掉点」的配置**；最快与保精度之间差 72 ms 延迟、代价是 −27 pp 成功率。③ **影响面被早期两任务口径低估**：INT8 伤 6/10 任务（t1 5/10、t4 2/10、t6 7/10、t7 5/10、t8 8/10、t9 6/10），缓存伤 7/10，池化伤 9/10——「task0 免疫」只对 task0 成立。④ **20 轮筛查 vs 100 轮全量**：cache=2 75%→78%、INT8 75%→72%（方向稳定），pool=2 **80%→72%**（20 轮是乐观偏差）⇒ 筛查级数据不足以定结论，前沿以本节 100 轮为准。⑤ 视觉侧补充：图像 2×2 池化 + replan=10 为 77%（不比 r5 的 72% 显著更好，p=0.52）；截断 SigLIP 层数是死路（13 层动作余弦 0.865）。⑥ 视觉缓存机制侦察（离线）：decode-only 省 72%（180→50 ms），但陈旧 prefix 的动作漂移显著（s=1 cos 0.96、s=2 0.92、s=5 0.76；换采样噪声基线 0.99）；整帧像素门控不优于盲目轮换，wrist 近景门控复用严格无损但只覆盖 ~10% 步。

**多 seed 复核（libero_spatial，各 100 轮）**：seed 7/8/9 下 BF16 = 99%/97%/100%，cache=2 = 78%/71%/72% ⇒ 代价 **−21~−28 pp，跨 seed 稳定**。

**跨套件复核（libero_10，官方 92.4；100 轮、seed 7、保活）**：BF16 **94/100 = 94%**（[87.4, 97.8]，L1 206 ms）；cache=2 **67/100 = 67%**（−27 pp，p=1.6e-6）；全 INT8 **68/100 = 68%**（[57.9, 77.0]，−26 pp，p=3.2e-6）⇒ **加速掉点跨套件普适**，幅度与 spatial（−21~−27 pp）相当。（INT8 前两次因同事手动重启中断，第三次完整跑完。）

**C. INT8 精度归因（校准数据被排除）**：FlashRT 的 INT8 激活量化走**运行时动态 scale**，`calibrate()` 对全 INT8 路径只取首帧；视觉/encoder 的**静态** INT8 被源码默认禁用（静态视觉 INT8 实测 cosine 0.991→0.282）。对拍：24 帧 vs 190 帧校准**输出逐位相同**；INT8 vs BF16 动作余弦 **0.930**（min 0.59）且跨运行重复 ⇒ 损失为固有量化误差，**加校准数据/换校准集无法挽回**。模块消融：encoder 拿走 2/3 加速、误差 encoder/decoder 各约一半。⚠️ INT8 有跨进程不确定性（同配置两次可逐位相同、第三次 max|Δ|≈2.0，疑 autotune 选核），单次小样本不可下结论。

**诚实边界**：各臂 n=100（10 tasks × 10 trials，CP95 宽 ±5–10 pp），但仍只 1 个套件（libero_spatial）、单 seed、纯仿真；L1 为保活/稳态口径（含集间静默的均值会高 ~60 ms）；INT8 跨进程不确定；pool=2 非训练配置（近似加速）。原始日志 `results/g5_flashrt/`（bench/闭环/对拍/server 日志全套）。

## 方法

### I/O 三层次（分清这三层是讲清项目的前提）

1. **运行时系统**（部署后每个请求）：
   - **入**：`observation/image` (224,224,3) uint8 + `observation/wrist_image` (224,224,3) uint8 + `observation/state` (8,) float（`eef_pos` 3 + `axisangle(eef_quat)` 3 + `gripper_qpos` 2）+ `prompt` str
   - **出**：`actions` (10, 7) float64 —— 10 步 × 7 维（6 DoF 位姿增量 + 夹爪）
   - 原始渲染是 256×256，客户端 `resize_with_pad` 到 224，并**旋转 180°**（`[::-1, ::-1]`）以匹配训练预处理
2. **构建流水线**（我们做的工程）：openpi 源码 @ `215abfb` + jetson-containers 29 包链 → 自包含镜像 `openpi:r36.4.tegra-aarch64-cu126-22.04-openpi`（33.9 GB，jax 0.5.3 + `XLA_FLAGS` 已烘焙）
3. **评测**：LIBERO `libero_spatial`（10 任务 × 50 trial = 500 episode，固定初始状态）→ 成功率

**不做什么**：不训练、不微调（当前阶段）；不改模型结构；不输出轨迹/控制量以外的东西；无真机。

### 三个预注册延迟口径

任何 Hz 数字必须标明属于哪一口径（制度化修「纯推理 Hz 与控制周期 Hz 混淆」这个坑）：

- **L1 纯推理** = Orin 本地单次策略推理墙钟，不含网络 → 「 Orin 能跑多快」。**已测**（表 1）
- **L2 控制周期** = obs → Orin 推理 → action 回仿真机的端到端往返 → 「闭环实际控制频率」。**未测**（G3）
- **L3 任务要求** = LIBERO 期望控制频率 → 参照系。**已核实 = 20 Hz**

「边缘实时性」的判据是 **L2 vs L3**，不是 L1。L1 只是引擎地板。

### 官方 eval 协议（源码核实，行号可查）

| 事实 | 来源 |
|---|---|
| `control_freq = 20` | `third_party/libero/libero/libero/envs/bddl_base_domain.py:63`、`envs/env_wrapper.py:27` |
| `replan_steps = 5`（默认） | `examples/libero/main.py:29` |
| 只取 chunk 前 5 步 | `examples/libero/main.py:148` `action_plan.extend(action_chunk[: args.replan_steps])` |
| assert chunk ≥ replan_steps | `examples/libero/main.py:145-147` |
| 同步阻塞、无 async prefetch | `examples/libero/main.py:127-153`（deque 空 → 阻塞 `client.infer()` → 取 5 → pop 1 → `env.step()`） |
| **循环内无 sleep / 无时钟对齐** | `examples/libero/main.py:104-158` 全循环 ⇒ 成功率与延迟无关 |
| `num_trials_per_task = 50`、`seed = 7` | `examples/libero/main.py:38,45` |
| `max_steps`：spatial 220 / object 280 / goal 300 / libero_10 520 / libero_90 400，另加 `num_steps_wait=10` | `examples/libero/main.py:60-71` |
| 官方架构本就是 client/server 分离 | `examples/libero/compose.yml`（`runtime` + `openpi_server`，均 `network_mode: host`） |
| 官方报告成功率：Spatial 98.8 / Object 98.2 / Goal 98.0 / Libero-10 92.4 / **Average 96.85** | `examples/libero/README.md` Results 表 |

⚠️ **96.85 是 4 个 suite 的平均，不是单 suite 数**。默认 `task_suite_name="libero_spatial"` ⇒ 单套件对标值是 **98.8**；`libero_90` 不在官方表内。

### 任务数与初始状态（实测）

| suite | 任务数 | `.pruned_init` 数 |
|---|---|---|
| libero_spatial / object / goal / 10 | 各 **10** | 各 10 |
| libero_90 | **90** | 90 |
| 合计 | 130 | 130 |

每个 `.pruned_init` 内含 **50 个初始状态**（`ndarray len 50`，元素 `(92,) float64` = MuJoCo qpos+qvel），与 `num_trials_per_task=50` 一一对应——**一 trial 一个固定初始状态，这就是官方成功率可复现的机制**。任务顺序由 `task_orders[0] = [0..9]` 固定。

## 讨论

### 项目故事被这组数字改写了（三次）

旧口径（沿用同硬件上另一个 VLA 项目的结论）是「Orin VLA ~2 Hz 进不了控制环」，听起来像**跑不动**。源码核实 + G3 闭环实测后，新口径是三段论：

1. π0.5 在 Orin 上 L1 ≈ 490-504 ms；LIBERO 是 20 Hz 控制、官方 eval 每 5 步重规划 ⇒ 预算 250 ms，**超支 ~2×**，真机只能出 ~10 Hz。
2. **`replan_steps` 是纯编排旋钮**——调到 10 把预算抬到 500 ms。但 G3 实测发现 **L1 不是常数**：同步闭环里 GPU 空转掉频（DVFS），L1 升到 587 ms ⇒ 117% 仍不可行；只有 async prefetch 让 GPU 持续忙（L1 回 504 ms）才拉回 ~101% 贴边。
3. **而 prefetch 又撞上第二堵墙**：推理 ≈ chunk 执行时间 ⇒ prefetch 必须提前 1 整 chunk 用旧 obs ⇒ obs 陈旧毁掉成功率（实测 sync 24/24 vs prefetch 0/24，95% CI 互不重叠）。**⇒「20 Hz 实时」与「准确」不可兼得**（该结论对 naive ~490–504 ms 推理成立），出路只有更快推理（G4/G5）或更低控制频率。
4. **G5 把「不可兼得」从绝对命题改成分层命题**（2026-11-24）：FlashRT 复现证明推理本身可压到 **INT8 128.6 ms / BF16 178.8 ms**（bench 连续口径），INT8/BF16=1.39× 精确命中 roofline 预测 1.37× ⇒ **naive 实现不是芯片天花板，「墙」里有 ~2.7× 是工程差距**。但全量闭环实测（表 7，各 100 轮）显示：**每一条把延迟压到 135–157 ms 的路都要拿精度换**（cache=2 78%、全 INT8 72%、视觉池化 72%，BF16 保 99%），且三个加速臂彼此无差别（p=0.41–0.52）。且 INT8 的掉点与校准无关（固有量化误差、24 帧=190 帧逐位相同），影响面达 6/10 任务。⇒ 修正后的唯一诚实表述：**Orin 上 π0.5 的前沿是两层的——207 ms/99%（BF16，replan=5 或 10 均可）与 135–157 ms/72–78%（缓存/量化/池化），没有无损加速；保精度调速靠调度层与工程优化。**

外加一条口径纪律：**LIBERO eval 没有实时 pacing，所以 benchmark 成功率与延迟是两条独立的轴**——复现 98.8 在 Orin 上 2 Hz 也能做到且**有效**（仿真按离散步推进、不等墙钟）；延迟只在**真机实时控制**里才是判据。把这两件事混成一个数字，正是同类项目最容易被打穿的地方。

### 控制频率 vs 推理速度：为什么不能靠「提高控制频率」解决，以及业界怎么解

一个自然疑问：既然一个去噪步只要 14.7ms，为什么不能把控制步（50ms）也压到接近 14.7ms，让画面更流畅、模型也跟得上？这混淆了两种完全不同的「步」：

| | 去噪步（14.7ms） | 控制步（50ms） |
|---|---|---|
| 本质 | **模型计算**（GPU 跑一遍 action expert） | 机器人**物理执行**一个动作（电机转一小段） |
| 由谁决定 | 模型结构 + 硬件算力 | 控制频率 20Hz（机器人动力学 + 任务 + 训练标定） |
| 能否改 | 能（减 num_steps、压模型） | 不能随便改（机器人/任务的固有属性） |

控制步是**机器人物理运动的时间**，不是计算——模型算得更快并不会让机器人电机转得更快。而且 π0.5 在 20Hz 数据上训练，动作幅度按「每步 50ms」标定；用 14.7ms 去执行会让动作错位。

**更关键：提高控制频率会让实时问题更糟，不是更好。** action chunking 下的实时约束是 `T_infer ≤ H / f_control`（推理时间 ≤ 一批动作的物理执行时间）：

- 现状：T_infer=515ms、H=10（replan=10）、f_control=20Hz ⇒ H/f_control=500ms，`515 ≤ 500` 勉强不成立。
- 若把 f_control 提到 68Hz（14.7ms/步）：H/f_control=10/68≈147ms，`515 ≤ 147` 差得更远——机器人 147ms 就吃完一批、却干等 368ms 才有下一批。

即**提高控制频率 = 机器人更快吃完 chunk = 留给模型的时间更少**。要满足约束只能：① 降 T_infer（压模型，真正的解）② 增 H（更长 chunk，但反应性下降）③ 降 f_control（更慢控制，但更不流畅/灵敏）——**唯独不能升 f_control**。

**业界通常的解法**（按「是否动模型」分）：
- **不动模型（编排层）**：① action chunking（π0.5 已用，一次预测 H 步摊薄推理）② async prefetch（执行当前 chunk 时后台算下一个；但 T_infer≈chunk 时长时撞 obs 陈旧墙，本项目实测 0/24）③ temporal ensembling（ACT 式，重叠相邻 chunk 并平均重叠动作，平滑运动、掩盖重规划边界，但不解决延迟）。
- **动模型（真正的解）**：④ 更快推理——量化/蒸馏/剪枝/TensorRT/更强边缘芯片，对 π0.5 即压 Gemma 2B prefill（占整次推理 41%，G5 靶子）⑤ 蒸馏成快速反应式策略。
- **改架构**：⑥ 分层/解耦控制（实践最常见）——快的小控制器（或经典控制器）跑高频（20Hz+），慢的 VLA 跑低频（如 2Hz）只输出高层目标/路点，快控制器插值追踪到路点；把「慢 VLA」与「快控制环」解耦，VLA 不必每个控制步都跑。

**一句话**：VLA 上边缘实时的难点不在「控制环不够快」，而在「**模型太慢、喂不饱控制环**」；解法是让模型更快（压缩）或把慢模型从快控制环解耦（分层），而不是提高控制频率。`T_infer ≤ H/f_control` 这个不等式是整个「边缘 VLA 实时性」问题的核心。

### 由此浮出的、没人在 Orin 上做过的实验

**`replan_steps` × 占空比 × 成功率 三方 Pareto**。重规划变少 → 反应性下降 → 成功率可能掉，这个 trade-off 的方向和幅度**未知、可测、且直接决定边缘上 VLA 该怎么调度**。openpi 官方无边缘支持，没人在 sm_87 上扫过这条曲线。这是 G4 / Top2 主交付物的内核，也是本项目区别于「跑通别人的 README」的地方。

### 诚实边界

- **无真机、纯仿真**：所有实时性结论都是「机器人时间预算 vs 实测墙钟」的算术，不是真机控制验证。
- **模型层零贡献**：用官方 fine-tuned 权重。复现 98.8 / 96.85 只是**校准步骤**（证明 harness 正确），不是成果；报告时必须标「官方报告值 vs 我复现值」。
- **「端侧运行时」不能过度声称**：运行时应含调度/资源管理/编排。当前有延迟解剖 + 一层调度实验（Top2 prefetch 墙已实测：sync 24/24 vs prefetch 0/24，95% CI 互不重叠），但离完整运行时仍远，用词需谨慎。
- **表 2 是推导值**，输入是实测 L1 + 源码协议参数；L2 已测（L2−L1 ≈ 7 ms，跨机网络开销可忽略、不吃余量）。
- **G5 数字的口径**（表 7）：bench 128.6/178.8 ms 是**连续运行（GPU 保持 boost）**口径；闭环 L1 为**保活/稳态**口径（若含 LIBERO 集间静默，均值会高约 60 ms，长静默后首查 ~405 ms）；各臂 **n=100（10 tasks × 10 trials）**、单 seed、仅 libero_spatial。**INT8 有跨进程不确定性**（同配置两次可逐位相同、第三次 max|Δ|≈2.0，疑 autotune 选核）。缓存/量化结论均基于 BF16 基座，未做叠加组合；「两层前沿」的 scope 限本套件/本 checkpoint。
- **构建可复现性缺口**：jetson-containers 构建链未 pin 上游 commit（除 openpi 本身 pin 在 `215abfb`），镜像 33.9 GB 未归档，只保留构建配方。

### 待办

- **G3 全量**：`libero_spatial` 500 episode 复现官方 98.8（≈3.5–5 h Orin 时间），记差值、分歧定位到层。（桥接冒烟 + L2 已完成：L2−L1 ≈ 7 ms。）
- **G4（主交付物）**：✅ **延迟分解 + quality 轴 + roofline 均已实测**。延迟分解（表 4）：prefix 368ms=71% / action expert 14.7ms/步=29%，num_steps→1 地板 383ms。quality 轴（表 5）：闭环 num_steps=10/5/1 各 100 ep = 99/100/98% ⇒ **n=100 下无可测损失（三档 95% CI 重叠，宽 5–7pp）**，但地板 383ms 仍 > 250ms 预算 ⇒ prefix 是墙根。roofline（表 6）：prefix 两段均 compute-bound（AI 266/998 ≫ 脊点 192）⇒ **weight-only INT4 零收益**、能挪 prefix 的只有 W8A8/TRT。
- **Top2 续**：✅ prefetch 墙已补到 **n=24**（sync 24/24 CI[85.8,100] vs prefetch 0/24 CI[0,14.2]，两 CI 互不重叠 ⇒ 统计功效已足、从 anecdote 升级为有支撑）；可再探更聪明方案（temporal ensembling / obs 预测）能否缓解陈旧，但机制上「推理≈chunk 时长 ⇒ 必陈旧 1 chunk」是硬约束。要钉到几个 pp 需 n≥100，方向与量级已定。
- **G5（已完成，表 7）**：✅ FlashRT Orin 复现（INT8 128.6 / BF16 178.8 ms bench，1.39×≈roofline 1.37×）+ 全量 100 轮闭环前沿（BF16 99%/207 ms；cache=2 78%/157 ms；全 INT8 72%/147 ms；池化 72%/135 ms）+ 精度归因（校准不是杠杆）。**结论：无无损加速配置**；保精度调速靠调度层与工程优化。后续可选：扩到官方 500 轮/套件与 libero_10 跨套件；INT8+cache 叠加；TRT 导出。
- **demo 页**：✅ 已上线 <https://ranpin.github.io/pi05-edge/>（三板块单页：4 条 rollout 视频 + 3 张三线表 + 动态 SVG 插图；main /docs 直推 + Pages）。
- **后期 Kaggle 微调**：少步推理微调（用 G4 的步数 Pareto 把前沿前推），闭合「训练→量化→部署→评测」全环。
