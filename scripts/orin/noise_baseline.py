"""基线：同一帧、不同噪声种子下的动作余弦（区分"噪声方差"与"陈旧 prefix 误差"）。"""
import glob
import os

import numpy as np

from flash_rt.frontends.torch.pi05_rtx import Pi05TorchFrontendRtx

CKPT = "/openpi_cache/openpi-assets/checkpoints/pi05_libero_pytorch"
CAP = "/FlashRT/capture_frames/task0"
pipe = Pi05TorchFrontendRtx(
    CKPT, num_views=2, num_steps=10, vision_pool_factor=1,
    vision_num_layers=27, cache_frames=1, use_cuda_graph=True,
    state_prompt_mode="fixed", denoise_trace=True,
)
files = sorted(glob.glob(os.path.join(CAP, "ep*_t*.npz")))[:8]
obs = []
for f in files:
    d = np.load(f)
    obs.append({"image": d["img"], "wrist_image": d["wrist"]})
pipe.set_prompt("pick up the black bowl between the plate and the ramekin and place it on the plate")
pipe.calibrate_with_real_data(obs)

rng = np.random.RandomState(123)
def mk(seed):
    return np.random.RandomState(seed).randn(10, 32).astype(np.float32)

def cos(a, b):
    a, b = a.ravel(), b.ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

for i in (0, 3, 5):
    n1 = mk(1)
    a1 = pipe.infer(obs[i], noise=n1)["raw_actions"]
    a1b = pipe.infer(obs[i], noise=n1)["raw_actions"]
    a2 = pipe.infer(obs[i], noise=mk(2))["raw_actions"]
    a3 = pipe.infer(obs[i], noise=mk(3))["raw_actions"]
    print(f"frame{i}: same_noise_cos={cos(a1, a1b):.4f}  "
          f"diff_noise_cos(1,2)={cos(a1, a2):.4f}  (1,3)={cos(a1, a3):.4f}  "
          f"(2,3)={cos(a2, a3):.4f}", flush=True)
print("NOISE_BASE_DONE")
