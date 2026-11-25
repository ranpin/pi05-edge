# pi05-edge

> 🎬 **在线 demo 页**：<https://ranpin.github.io/pi05-edge/> — LIBERO rollout 视频 + num_steps 性能解剖 + 实时性结论

把 Physical Intelligence 的 **π0.5**（[openpi](https://github.com/Physical-Intelligence/openpi)，`pi05_libero`）部署到 **Jetson AGX Orin**，在 **LIBERO** 上跑闭环评测，并做 Orin 上的性能解剖与 action-chunk 调度。

> **定位**：边缘部署 / 推理优化项目——不训练、不微调（微调在后期 Kaggle 阶段，且必须服务部署主线）。主交付物 = **Orin 性能解剖 + action-chunk 调度层**；TRT/量化是加分项，不通就写成墙结论。

## 核心结果（截至 2026-11-25）

**G2 · π0.5 在 Orin 上的纯推理延迟（L1 口径，自包含容器，重启后官方复跑两轮）**

| 指标 | run #1 | run #2 | 首轮基线 |
|---|---|---|---|
| mean 延迟 | **487.7 ms** | 494.3 ms | 500.3 ms |
| 吞吐 | **2.05 Hz** | 2.02 Hz | 2.00 Hz |
| per-action（H=10） | 48.8 ms | 49.4 ms | 50.0 ms |
| action chunk | (10, 7) | (10, 7) | (10, 7) |
| 设备 | CudaDevice(id=0) | CudaDevice(id=0) | CudaDevice(id=0) |

**头条发现**：LIBERO 是 **20 Hz** 控制、官方 eval 每 **5** 步重规划 ⇒ 每次查询预算 250 ms，而 naive JAX 推理 ~490 ms，**超支 ~2×**。**G4 解剖**：延迟 **71% 在 prefix**（SigLIP + Gemma 2B prefill）、29% 在 action expert（14.7 ms/去噪步）；闭环实测 num_steps 10→5→1 成功率 **99/100/98%（100 轮，减步免费）**，但 prefix 地板 383 ms 仍跨不过 250 ms 预算。

**G5（2026-11-25 收官）**：用 roofline 预判「只有 8 位整数量化能压动 prefix」，接入开源 FlashRT 后实测 **INT8 128.6 ms（7.8 Hz，3.8× vs naive）**，INT8/BF16 = **1.39×** 精确命中预测的 **1.37×**。**全量 100 轮闭环前沿**（libero_spatial，10 tasks × 10 trials）：

| 臂 | 成功率 | L1 | 说明 |
|---|---|---|---|
| BF16（replan=5 或 10） | **98.8%（官方规模 500 轮，494/500）** | **207 ms** | 官方协议下即实时（占空比 83%）；3 seeds 复核 97–100% |
| cache_frames=2 | 78%（p=1.7e-6） | 157 ms | 加速但掉点 |
| 全 INT8 W8A8 | 72%（p=1.4e-8） | 147 ms | 加速但掉点 |
| 视觉 2×2 池化 | 72%（p=1.4e-8） | 135 ms | 训练-free 近似 |

⇒ **没有「省时且不掉点」的配置**（三种加速手段成功率彼此无差别、均 72–78%）；**跨套件复核**（libero_10，官方 92.4）：BF16 **94%** → cache=2 **67%**（−27 pp，p=1.6e-6），代价跨套件普适且长程更重。INT8 精度损失经源码核实与逐位对拍证明**与校准数据无关**（24 帧与 190 帧校准输出完全一致）。详见 [docs/TECH_REPORT.md](docs/TECH_REPORT.md)、[docs/REPORT.md](docs/REPORT.md) 与[在线 demo](https://ranpin.github.io/pi05-edge/)。

## 快速开始

本项目依赖 Orin 上的 33.9 GB 自包含镜像与官方 checkpoint，**无法在本地一键运行**。复现 L1 测量的确切命令、观测构造与官方 eval 协议见 [docs/METHODOLOGY.md §3–§4](docs/METHODOLOGY.md)；最小复现即：

```bash
docker run --rm --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e OPENPI_DATA_HOME=/openpi_cache \
  -v <orin-workdir>/g2_verify.py:/g2_verify.py:ro \
  -v <orin-workdir>/openpi_cache:/openpi_cache \
  openpi:r36.4.tegra-aarch64-cu126-22.04-openpi python3 /g2_verify.py
```

## 闸门状态

| 闸门 | 内容 | 状态 |
|---|---|---|
| P0 | 装 docker + 现场 build `openpi` 容器（jetson-containers，无预构建镜像） | ✅ 2026-10-29 |
| G1 | LIBERO 仿真在仿真机跑通 | ✅ 2026-10-27 |
| G2 | π0.5 在 Orin 容器内单次推理 + 实测 L1 | ✅ 2026-10-30 |
| G3 | 桥接闭环 + 复现官方成功率 | ✅ 冒烟 2/2 + L2−L1≈7ms + prefetch 墙；100 ep 校准 99%（全量 500 ep 待跑） |
| G4 | Orin 性能解剖（**主交付物**） | ✅ 延迟分解（prefix 71% / expert 29%）+ quality 轴（减步免费） |
| Top2 | action-chunk 调度层 | ✅ prefetch 墙实测（「实时 vs 准确」不可兼得） |
| G5 | 量化压 prefix + 实时/精度前沿 | ✅ FlashRT INT8 128.6 ms（1.39×≈roofline 1.37×）；全量 100 轮前沿 BF16 99%/207 ms vs 加速臂 72–78%/135–157 ms；跨套件 libero_10 94%→67%；INT8 归因（校准无关） |

## 文档

- [docs/TECH_REPORT.md](docs/TECH_REPORT.md) — 技术报告草稿（systems/measurement：roofline 预测验证 + 全量 100 轮六臂前沿 + 跨套件 + 负结果）
- [docs/REPORT.md](docs/REPORT.md) — 呈现主页面：摘要 → 核心结果 → 方法 → 讨论
- [docs/METHODOLOGY.md](docs/METHODOLOGY.md) — 来源与版本表、三口径定义、官方 eval 协议、复现命令
- [docs/PROBLEMS.md](docs/PROBLEMS.md) — 全流程问题记录（build 十坑、GPU 驱动挂死、torch 阻塞解除）

## 仓库结构

```
scripts/orin/   # Orin 上的脚本（g2_verify / g4_profile / serve_policy_numsteps）
scripts/sim/    # 仿真机上的脚本（G3 bridge client / 延迟探针）
docs/           # 论文式文档（REPORT / METHODOLOGY / PROBLEMS）+ demo 展示页（index.html，Pages 源）
results/        # 原始评测数据（G4 quality 轴、G5 全量/跨套件闭环 JSONL 与 bench 日志）
```

## License

代码 [MIT](LICENSE)；文档 [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)。Copyright (c) 2026 ranpin。
