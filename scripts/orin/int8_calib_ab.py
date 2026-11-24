"""验证：INT8 校准帧是否影响动作输出（与 BF16 对拍）。

env:
  CAP_TASK   默认 task1
  CALIB_IDX  校准用第几帧（单帧路径只会用到这一帧）
  OUT_NPY    输出动作 npy
运行时不设 FVK_PI05_RTX_FORCE_INT8 → BF16；设为 1 → INT8 W8A8。
"""
import glob
import json
import os

import numpy as np

from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

CKPT = "/openpi_cache/openpi-assets/checkpoints/pi05_libero_pytorch"
CAP = "/FlashRT/capture_frames"
TASK = os.environ.get("CAP_TASK", "task1")
IDX = int(os.environ.get("CALIB_IDX", "0"))
OUT = os.environ["OUT_NPY"]
N = int(os.environ.get("N_FRAMES", "60"))
PROMPT = {"task0": "pick up the black bowl between the plate and the ramekin and place it on the plate",
          "task1": "pick up the black bowl next to the ramekin and place it on the plate"}[TASK]

files = sorted(glob.glob(os.path.join(CAP, TASK, "ep*_t*.npz")))[:N]
obs = []
for f in files:
    d = np.load(f)
    obs.append({"image": d["img"], "wrist_image": d["wrist"]})

pipe = Pi05TorchFrontendRtx(
    CKPT, num_views=2, num_steps=10, vision_pool_factor=1,
    vision_num_layers=27, cache_frames=1, use_cuda_graph=True,
    state_prompt_mode="fixed", denoise_trace=True,
)
pipe.set_prompt(PROMPT)
_cdirs = os.environ.get("CALIB_DIRS")
if _cdirs:
    stride = int(os.environ.get("CALIB_STRIDE", "1"))
    calib = []
    for d in _cdirs.split(","):
        for f in sorted(glob.glob(os.path.join(d, "ep*_t*.npz")))[::stride]:
            dd = np.load(f)
            calib.append({"image": dd["img"], "wrist_image": dd["wrist"]})
    pipe.calibrate(calib)
    print(f"multi-frame calib N={len(calib)}", flush=True)
else:
    pipe.calibrate([obs[IDX]])
print(f"calibrated with frame {IDX}; running {len(obs)} frames", flush=True)

import time
acts, times = [], []
for i, o in enumerate(obs):
    noise = np.random.RandomState(1000 + i).randn(10, 32).astype(np.float32)
    t0 = time.perf_counter()
    acts.append(np.asarray(pipe.infer(o, noise=noise)["raw_actions"], dtype=np.float32))
    times.append((time.perf_counter() - t0) * 1000.0)
times = np.array(times)
print(f"latency p50={np.median(times):.1f} mean={times.mean():.1f} min={times.min():.1f}", flush=True)
np.save(OUT, np.stack(acts))
print(f"saved {OUT}; int8={os.environ.get('FVK_PI05_RTX_FORCE_INT8','0')} calib={IDX}", flush=True)
print("CALIB_AB_FRAME_DONE")
