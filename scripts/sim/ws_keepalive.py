"""验证：3s 冷间隙中插入 keep-alive 哑推理，查询调用是否回到稳态延迟。"""
import glob, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from openpi_client import websocket_client_policy as wcp
CAP = os.path.join(HERE, "capture_frames", "task1")
d = np.load(sorted(glob.glob(os.path.join(CAP, "ep*_t*.npz")))[0])
el = {"observation/image": d["img"], "observation/wrist_image": d["wrist"],
      "prompt": "pick up the black bowl next to the ramekin and place it on the plate"}
client = wcp.WebsocketClientPolicy("30.245.40.99", 8000)
def call(e):
    t0 = time.perf_counter(); r = client.infer(e); return (time.perf_counter()-t0)*1000, r["server_timing"]["infer_ms"]
for _ in range(4): call(el)  # warm
cold, warm_ka = [], []
for i in range(8):
    time.sleep(3.0)                    # 模拟 env reset 静默
    l2, s = call(el); cold.append(s)
    # 下一次：3s 静默由 12 次 keep-alive 填充
    for _ in range(12):
        time.sleep(0.25); call(el)
    time.sleep(3.0)
    for _ in range(11):
        time.sleep(0.25); call(el)
    l2, s = call(el); warm_ka.append(s)
c, w = np.array(cold), np.array(warm_ka)
print(f"cold(3s静默后): p50={np.median(c):.1f} max={c.max():.1f}")
print(f"keep-alive后查询: p50={np.median(w):.1f} max={w.max():.1f} min={w.min():.1f}")
print("KEEPALIVE_DONE")
