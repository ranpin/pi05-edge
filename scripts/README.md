# scripts/ 脚本一览

脚本按运行机器分两个目录：**`orin/`** = Jetson AGX Orin 推理端（容器内跑）；**`sim/`** = 仿真机端（LIBERO client，RTX 3070 / Ubuntu 24.04，pin 死的老依赖栈，**绝不装 torch**）。环境与版本见 [../docs/METHODOLOGY.md](../docs/METHODOLOGY.md)，复现命令见其 §3–§4。

## orin/ · JAX 测量线（canonical，G2/G4 主交付物）

依赖 openpi 自包含容器（jax 0.5.3）+ 官方 `pi05_libero` checkpoint。

| 脚本 | 用途 | 输入 → 输出 |
|---|---|---|
| `g2_verify.py` | G2：单次推理跑通 + L1 纯推理延迟（in-process、无网络，3 warmup + N=20） | dummy 观测（`make_libero_example`）→ 延迟统计（mean/Hz/per-action）打印 |
| `g4_profile.py` | G4：num_steps 扫描（10/5/3/2/1）分解延迟 = prefix + N×per_step | dummy 观测 → 各档 L(N)，反解 prefix 368 ms / 每步 14.7 ms |
| `g4_prefix_profile.py` | G4：prefix 再拆一层——SigLIP 图像编码 vs Gemma 2B prefill 分别 JIT 计时 | dummy 观测 → 各子相位耗时 |
| `g4_roofline.py` | G4：实测设备峰值 + 逐相位 FLOPs/访存 → roofline 判 compute/memory-bound 与量化收益 | dummy 观测 + 设备基准 → 逐相位 AI/bound/roof/利用率 |
| `serve_policy_numsteps.py` | G4 quality 轴：可配 num_steps 的 websocket 策略 server（改自官方 `serve_policy.py`，不改 openpi 源码；改值须重启） | `--num_steps N` + checkpoint → `ws://:8000` 策略服务 |

## orin/ · FlashRT 量化线（canonical，G5）

依赖 FlashRT（sm_87 现场编译）+ 转换后的 `pi05_libero_pytorch` 权重 + 真实捕获帧。

| 脚本 | 用途 | 输入 → 输出 |
|---|---|---|
| `int8_calib_ab.py` | INT8 校准 A/B 对拍：证明校准帧/校准量不影响输出（24 帧 = 190 帧逐位相同） | 捕获帧 npz + env（`CAP_TASK`/`CALIB_IDX`/`OUT_NPY`）→ 动作 npy |
| `noise_baseline.py` | 基线：同帧换噪声种子的动作余弦（区分「采样噪声」与「陈旧 prefix 误差」） | task0 捕获帧 → 余弦统计打印 |
| `vision_sweep.py` | 视觉旋钮侦察：`vision_num_layers` / `vision_pool_factor` 的延迟-动作余弦 | task1 60 帧 + env（`VL_LAYERS`/`VL_POOL`）→ 动作 npy + 延迟 |
| `staleness_divergence.py` | 陈旧 prefix 的动作漂移 vs 陈旧帧数/像素变化（缓存方案可行性核心实验） | `CAPTURE_DIR` 捕获帧 → JSONL（一行一个 (anchor, s)） |
| `dvfs_gap_test.py` | DVFS 复验：推理间插不同空闲间隙，测掉频对延迟的影响 | `real_obs_task1.npz` + gap_ms → 各间隙延迟 |

## sim/ · 闭环评测与分析（canonical）

| 脚本 | 用途 | 输入 → 输出 |
|---|---|---|
| `eval_libero_bridge.py` | G3 闭环评测 client（改自官方 LIBERO eval：torch-free、记 L1/L2、支持 `--prefetch` 与 KEEPALIVE 保活） | `--host <Orin IP>` + 任务套件参数 → 逐 episode JSONL |
| `probe_server_latency.py` | DVFS 探针：固定 obs、只变调用间隔，隔离 GPU 掉频变量 | `--host` / `--gap` → server L1 / client L2 打印 |
| `analyze_full_suite.py` | 全量 100 轮统计：per-task 成功率 + Clopper-Pearson 95% CI + Fisher 检验 + L1 均值 | 各臂闭环 JSONL → 对比表打印 |
| `analyze_frames.py` | 逐帧像素变化统计（缓存门控前置侦察：MAD / patch 静态比例） | `CAPTURE_DIR` 帧 npz → 逐帧指标 + 汇总 |
| `gate_signals.py` | 细粒度门控信号（wrist MAD / patch 静态比例）与动作漂移对齐，评估复用前沿 | 捕获帧 + 漂移 JSONL → 各信号阈值下的 (复用率, cos) |
| `make_logicfig.py` | 画图：实验逻辑链（demo/报告图 1） | 内置实测数字 → `docs/assets/fig1_logic_chain.png` |
| `make_techfigs.py` | 画图：roofline 预测 vs 实测（图 2）+ 延迟-成功率前沿（图 3） | 内置实测数字 → `docs/assets/fig2_roofline.png` / `fig3_frontier.png` |
| `openpi_client/` | vendored 官方 openpi-client v0.1.0 纯 Python 协议（Apache-2.0；装官方包会顶 numpy≥1.26 搞崩仿真机老栈） | —（库，供上述 client 脚本 import） |

## sim/ · 历史调试（一次性/已被取代，仅存档）

| 脚本 | 用途 | 输入 → 输出 |
|---|---|---|
| `ws_bench.py` | websocket 微基准：250 ms 间隙 vs 3 s 冷间隙的 server 延迟分布 | 捕获帧 → 延迟分布打印 |
| `ws_keepalive.py` | 验证冷间隙插 keep-alive 哑推理可回到稳态延迟（结论已并入 eval client 的 KEEPALIVE） | 捕获帧 → cold / keep-alive 对比打印 |
| `patch_keepalive.py` | 一次性补丁工具：给 `eval_libero_bridge.py` 注入 KeepAlive 线程（已应用，勿重跑） | 脚本源码 → 打补丁后的源码 |

## 未入库脚本（在机器上）

- G1 验证脚本 `g1_validate2.py`：仿真机 `<sim-workdir>/pi05_orin/`。
- FlashRT server（`flashrt_server.py`）与 JAX→PyTorch 低内存转换脚本：Orin 工作目录（见 [../docs/PROBLEMS.md](../docs/PROBLEMS.md) 坑 16、[../docs/G5_EXPERIMENT_DESIGN.md](../docs/G5_EXPERIMENT_DESIGN.md) §4）。