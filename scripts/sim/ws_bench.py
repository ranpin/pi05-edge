"""websocket 微基准：固定 obs，测 server infer_ms 分布（250ms 间隙 vs 3s 冷间隙）。"""
import glob
import json
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from openpi_client import websocket_client_policy as wcp

CAP = os.path.join(HERE, "capture_frames", "task1")
files = sorted(glob.glob(os.path.join(CAP, "ep*_t*.npz")))[:3]
obs_list = []
for f in files:
    d = np.load(f)
    obs_list.append({"image": d["img"], "wrist_image": d["wrist"]})
PROMPT = "pick up the black bowl next to the ramekin and place it on the plate"

client = wcp.WebsocketClientPolicy("30.245.40.99", 8000)
print("metadata:", client.get_server_metadata(), flush=True)
el = {"observation/image": obs_list[0]["image"],
      "observation/wrist_image": obs_list[0]["wrist_image"],
      "prompt": PROMPT}


def run(gap_s, n, label, rotate=False):
    srv, l2 = [], []
    for i in range(n):
        e = dict(el)
        if rotate:
            o = obs_list[i % len(obs_list)]
            e["observation/image"] = o["image"]
            e["observation/wrist_image"] = o["wrist_image"]
        if gap_s:
            time.sleep(gap_s)
        t0 = time.perf_counter()
        r = client.infer(e)
        l2.append((time.perf_counter() - t0) * 1000)
        srv.append(r.get("server_timing", {}).get("infer_ms", float("nan")))
    s = np.array(srv)
    l = np.array(l2)
    print(f"[{label}] n={n} server p50={np.median(s):.1f} p95={np.percentile(s,95):.1f} "
          f"max={s.max():.1f} min={s.min():.1f} | L2 p50={np.median(l):.1f} "
          f"mean(srv)={s.mean():.1f}", flush=True)
    return s, l

# 预热（并建立对话）
run(0.25, 5, "warmup")
run(0.25, 40, "fixed-obs gap250ms")
run(0.25, 40, "rotating-obs gap250ms", rotate=True)
run(3.0, 10, "fixed-obs gap3s")
print("WS_BENCH_DONE")
