"""全量补测（10 tasks × 10 trials）与既有 20 轮筛查结果对比。

用法：python analyze_full_suite.py <full_bf16.jsonl> <full_cache2.jsonl> <full_int8.jsonl>
输出：各臂 per-task 成功率、合计、Clopper-Pearson 95% CI、Fisher vs BF16 基线、L1 均值。
"""
import json
import sys
from collections import defaultdict
from math import comb


def load(p):
    eps = [json.loads(l) for l in open(p) if l.strip()]
    return [d for d in eps if "task_id" in d]


def cp_ci(k, n, alpha=0.05):
    def cdf(kk, nn, p):
        return sum(comb(nn, i) * p**i * (1 - p) ** (nn - i) for i in range(0, kk + 1))

    lo, hi = 0.0, 1.0
    for _ in range(200):
        m = (lo + hi) / 2
        if 1 - cdf(k - 1, n, m) >= alpha / 2:
            hi = m
        else:
            lo = m
    low = hi
    lo, hi = 0.0, 1.0
    for _ in range(200):
        m = (lo + hi) / 2
        if cdf(k, n, m) >= alpha / 2:
            lo = m
        else:
            hi = m
    return low, lo


def fisher(a, b, c, d):
    n = a + b + c + d
    r1, c1 = a + b, a + c

    def p(x):
        return comb(r1, x) * comb(n - r1, c1 - x) / comb(n, c1)

    p0 = p(a)
    return sum(p(x) for x in range(max(0, c1 - (n - r1)), min(r1, c1) + 1) if p(x) <= p0 + 1e-12)


def summarize(name, eps):
    by_task = defaultdict(lambda: [0, 0])
    l1 = []
    for d in eps:
        t = d["task_id"]
        by_task[t][1] += 1
        by_task[t][0] += int(d["success"])
        if d.get("server_infer_mean_ms"):
            l1.append(d["server_infer_mean_ms"])
    k = sum(v[0] for v in by_task.values())
    n = sum(v[1] for v in by_task.values())
    lo, hi = cp_ci(k, n)
    per_task = " ".join(f"t{t}:{by_task[t][0]}/{by_task[t][1]}" for t in sorted(by_task))
    fails = [d for d in eps if not d["success"]]
    timeouts = sum(1 for d in fails if d.get("steps", 0) >= 230)
    print(f"{name:12s} {k}/{n} = {k/n:.1%}  CP95=[{lo:.1%},{hi:.1%}]  "
          f"L1={sum(l1)/len(l1):.0f}ms  fails={len(fails)}(超时{timeouts})")
    print(f"             {per_task}")
    return k, n


if __name__ == "__main__":
    arms = {}
    for p in sys.argv[1:]:
        name = p.rsplit("/", 1)[-1].replace("full_", "").replace(".jsonl", "")
        arms[name] = load(p)
    print("== 全量 10 tasks × 10 trials ==")
    stats = {name: summarize(name, eps) for name, eps in arms.items()}
    base = stats.get("bf16")
    if base:
        for name, (k, n) in stats.items():
            if name == "bf16":
                continue
            print(f"Fisher {name} vs bf16: p={fisher(k, n - k, base[0], base[1] - base[0]):.3f}")
    print("\n== 既有 20 轮筛查（task0/1）==")
    for f, label in [("results/g5_flashrt/closedloop_bf16_keepalive_n10.jsonl", "bf16-20"),
                     ("results/g5_flashrt/closedloop_bf16_cache2_n10.jsonl", "cache2-20"),
                     ("results/g5_flashrt/closedloop_fullint8_n10.jsonl", "int8-20")]:
        try:
            summarize(label, load(f))
        except FileNotFoundError:
            print(label, "missing")
