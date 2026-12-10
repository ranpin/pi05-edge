# sim/ · 仿真机端脚本（LIBERO client）

脚本用途一览（脚本 | 用途 | 输入→输出，含 canonical 与历史调试标注）见 [../README.md](../README.md)。

本目录在仿真机上运行（RTX 3070 / Ubuntu 24.04，pin 死的 numpy 1.22.4 老依赖栈，**绝不装 torch**）；`openpi_client/` 为 vendored 官方协议库（Apache-2.0）。G1 验证脚本 `g1_validate2.py` 在仿真机 `<sim-workdir>/pi05_orin/`，尚未入库。