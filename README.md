# pi05-edge

把 Physical Intelligence 的 **π0.5**（[openpi](https://github.com/Physical-Intelligence/openpi)，`pi05_libero`）部署到 **Jetson AGX Orin** 边缘芯片，在 **LIBERO** 仿真里跑闭环评测，用实测回答三个问题：**有多慢、慢在哪、压快之后掉多少精度**。π0.5 是「视觉-语言-动作」模型：输入相机图像 + 一句指令，输出一段机器人动作。本项目不训练、不微调、纯仿真无真机，主交付物 = Orin 性能解剖 + action-chunk 调度分析。

> 🎬 **在线 Demo**：<https://ranpin.github.io/pi05-edge/> — LIBERO rollout 视频 + num_steps 性能解剖 + 实时性结论
>
> 📊 **技术报告（定稿 v1.0）**：[docs/TECH_REPORT.md](docs/TECH_REPORT.md)

## 核心结果

**一句话结论**：π0.5 在 Orin 上经工程优化后**可以既实时又准确**（BF16，207 ms / 99%）；但把延迟再压到 135–157 ms 的每条路（缓存 / 量化 / 池化）都把成功率打到 72–78%——**没有「省时且不掉点」的配置**。

**延迟压缩链**（Jetson AGX Orin 32 GB，`pi05_libero` 官方权重；bench 连续运行口径 = GPU 保持 boost；L1 = 单次推理墙钟，不含网络）：

| 实现 | 延迟 | 吞吐 | 说明 |
|---|---|---|---|
| naive JAX BF16（本项目 G2 基线） | 487.7 ms | 2.05 Hz | in-process，N=20，重启后两轮复跑 487.7–494.3 ms |
| FlashRT BF16（kernel 融合 + CUDA graph） | 178.8 ms | 5.59 Hz | 工程差距 ~2.7× |
| **FlashRT INT8 W8A8** | **128.6 ms** | **7.77 Hz** | INT8/BF16 = **1.39× ≈ roofline 预测 1.37×** |

**闭环前沿**（LIBERO `libero_spatial`，10 tasks × 10 trials = 100 轮/臂，seed 7，保活口径；成功率 = 环境 `done`）：

| 臂 | 成功率 | 稳态 L1 | 说明 |
|---|---|---|---|
| **BF16（replan=5 或 10）** | **99%** | **207 ms** | 官方规模 500 轮 **494/500 = 98.8%**，与官方报告一致；3 seeds 复核 97–100% |
| cache_frames=2（视觉缓存） | 78% | 157 ms | vs BF16 p=1.7e-6 |
| 全 INT8 W8A8 | 72% | 147 ms | p=1.4e-8 |
| 视觉 2×2 池化 | 72% | 135 ms | p=1.4e-8，训练-free 近似 |

**关键发现**（大白话）：

- **预算**：LIBERO 是 20 Hz 控制、官方 eval 每 5 步重规划 ⇒ 每次查询只有 **250 ms** 预算；naive 推理 ~490 ms，**超支 ~2×**。
- **慢在哪**：**71% 在 prefix**（SigLIP 图像编码 + Gemma 2B prefill）、29% 在 action expert（14.7 ms/去噪步）。去噪步 10→5→1 成功率 **99/100/98%**（各 100 轮，无可测损失），但地板 383 ms 仍超预算——**减步必要但不充分，要破墙必须压 prefix**。
- **保精度实时点**：BF16 + 官方 replan=5，稳态 207 ms < 250 ms 预算（占空比 83%）；前提是 GPU 两次推理间不掉出 boost（长空闲后首查 ~405 ms，可用保活或锁频消除）。
- **加速代价普适**：跨套件 `libero_10`（官方 92.4）BF16 **94%** → cache=2 **67%** / INT8 **68%**；多 seed（7/8/9）代价稳定 **−21~−28 pp**。INT8 掉点经源码核实 + 逐位对拍证明**与校准数据无关**（24 帧与 190 帧校准输出完全一致），是固有量化误差。

完整数据与口径见 [docs/TECH_REPORT.md](docs/TECH_REPORT.md)、[docs/REPORT.md](docs/REPORT.md) 与[在线 demo](https://ranpin.github.io/pi05-edge/)。

## 文档导航

| 文档 | 内容 |
|---|---|
| [TECH_REPORT.md](docs/TECH_REPORT.md) | 技术报告定稿 v1.0（systems/measurement）：roofline 预测验证 + 官方 500 轮复现 + 100 轮六臂前沿 + 跨套件/多 seed + 两条负结果 |
| [REPORT.md](docs/REPORT.md) | 呈现主页面：摘要 → 核心结果（表 1–7）→ 方法 → 讨论 |
| [METHODOLOGY.md](docs/METHODOLOGY.md) | 来源与版本表、三个延迟口径（L1/L2/L3）、官方 eval 协议、复现命令 |
| [PROBLEMS.md](docs/PROBLEMS.md) | 全流程问题记录（19 坑：容器构建、GPU 驱动挂死、torch 阻塞解除、INT8 归因等） |
| [G5_EXPERIMENT_DESIGN.md](docs/G5_EXPERIMENT_DESIGN.md) | G5 实验设计与执行记录：FlashRT 复现 + 缓存侦察 + 文献新颖性评估 |

## 目录结构

```
pi05-edge/
├── scripts/                        # 脚本用途一览见 scripts/README.md
│   ├── orin/                       # Orin 推理端：JAX 测量线（g2_verify / g4_profile /
│   │                               #   g4_prefix_profile / g4_roofline / serve_policy_numsteps）
│   │                               #   + FlashRT 量化线（int8_calib_ab / noise_baseline /
│   │                               #   vision_sweep / staleness_divergence / dvfs_gap_test）
│   └── sim/                        # 仿真机端：eval_libero_bridge（闭环 client）/ probe_server_latency /
│                                   #   analyze_full_suite / analyze_frames / gate_signals / 画图脚本
│                                   #   + vendored openpi_client/（官方协议，Apache-2.0）
├── docs/                           # 技术报告 / 呈现页 / 方法 / 问题记录 / G5 设计（见上表）
│   ├── index.html                  # 在线 demo 页（GitHub Pages 源）
│   └── assets/                     # 报告插图 + rollout 视频
├── results/                        # 原始评测数据（JSONL / 日志 / npy）
│   ├── g3_prefetch/                # sync vs prefetch 对照（n=6 / n=24）
│   ├── g4_quality/                 # num_steps=10/5/1 闭环各 100 轮
│   ├── g4_roofline/                # roofline 干净单轮日志
│   └── g5_flashrt/                 # bench / 六臂闭环 / 跨套件 / 多 seed / 校准对拍 acts/
├── README.md
└── LICENSE
```

## 进展与计划

- [x] P0：Orin 现场 build openpi 自包含容器（33.9 GB，jax 0.5.3 + XLA_FLAGS 绕开 Tegra sm_87 崩溃）
- [x] G1/G2：LIBERO 仿真跑通 + π0.5 单次推理实测 L1 = 487.7 ms（2.05 Hz）
- [x] G3：跨机桥接闭环（L2−L1 ≈ 7 ms）+ DVFS 掉频机制 + prefetch 墙（sync 24/24 vs prefetch 0/24，CI 互不重叠）
- [x] G4：延迟分解（prefix 71% / expert 29%）+ 减步 quality 轴（99/100/98%）+ roofline（W8A8 是唯一杠杆）
- [x] G5：FlashRT INT8 128.6 ms 复现 + 官方规模 500 轮 98.8% + 100 轮六臂前沿 + 跨套件/多 seed 复核 + INT8 校准无关归因
- [x] 技术报告定稿 v1.0 + 在线 demo 页上线
- [ ] 其余 LIBERO 套件覆盖（object / goal 未跑；spatial / libero_10 已做）
- [ ] TRT 导出与 INT8+cache 叠加组合（G5 后续可选项）
- [ ] 更聪明的调度缓解 prefetch 陈旧（temporal ensembling / obs 预测 / RTC 式校正；机制上「推理 ≈ chunk 时长 ⇒ 必陈旧 1 chunk」是硬约束）
- [ ] 后期 Kaggle 少步推理微调（把前沿前推，闭合「训练→量化→部署→评测」全环）
- [ ] 可复现性缺口：33.9 GB 镜像未归档、jetson-containers 构建链未 pin 上游、功耗模式未锁（见 METHODOLOGY §7）

## 快速开始

本项目依赖 Orin 上的 33.9 GB 自包含镜像与官方 checkpoint，**无法在本地一键运行**。复现 L1 测量的确切命令、观测构造与官方 eval 协议见 [docs/METHODOLOGY.md §3–§4](docs/METHODOLOGY.md)；最小复现即：

```bash
docker run --rm --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e OPENPI_DATA_HOME=/openpi_cache \
  -v <orin-workdir>/g2_verify.py:/g2_verify.py:ro \
  -v <orin-workdir>/openpi_cache:/openpi_cache \
  openpi:r36.4.tegra-aarch64-cu126-22.04-openpi python3 /g2_verify.py
```

闭环评测与 G5 量化实验的脚本用法见 [scripts/README.md](scripts/README.md)。

## 许可与致谢

代码 [MIT](LICENSE)；文档 [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)。Copyright (c) 2026 ranpin。

- 模型与权重：[Physical Intelligence openpi](https://github.com/Physical-Intelligence/openpi)（`pi05_libero` 官方 fine-tuned 权重，pin `215abfb`）
- 推理引擎：[FlashRT](https://github.com/flashrt-project/FlashRT)（@ `ee0408c`，sm_87 现场编译）
- 评测基准：[LIBERO](https://libero-project.github.io/)（openpi submodule）
- 容器构建：[jetson-containers](https://github.com/dusty-nv/jetson-containers)
- `scripts/sim/openpi_client/` vendored 自官方 openpi-client v0.1.0（Apache-2.0）