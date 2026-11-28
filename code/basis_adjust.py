"""
basis_adjust.py —— 基/嵌入调整实验

对比四种"看起来都在改基"的操作，它们对格和目标的影响完全不同：

  A. 幺模换基（随机行运算 + 行置换）：L' = U L，U 幺模  =>  格不变、距离度量不变，
     解码规则不变；改变的只是 LLL 的"起点"，因此可能改变 Babai 的落点。
  B. 改 LLL 参数 delta：格不变，约化质量变，Babai 的近似倍数变。
  C. 改 C（数据列加权）：格变了，而且距离度量被拉伸 —— 目标残差项被放大 C 倍。
  D. 改 h（Kannan 末列）：格变了，目标向量长度从 sqrt(n) 变成 sqrt(n+h^2)。

本文件实现 A、B 的实测；C、D 的实测在 run_experiments.py 的主实验表里。
"""
from __future__ import annotations

import random
import time

import lattice as lat
import routes


def random_unimodular(m, rng, steps=None, p_add=0.5, k=None):
    """随机幺模矩阵：若干次"行 i += ±行 j"与一次行置换，det = ±1。"""
    k = k or m
    U = [[1 if i == j else 0 for j in range(m)] for i in range(m)]
    steps = steps if steps is not None else 3 * m
    for _ in range(steps):
        i, j = rng.randrange(m), rng.randrange(m)
        if i == j:
            continue
        s = 1 if rng.random() < 0.5 else -1
        for c in range(m):
            U[i][c] += s * U[j][c]
    # 随机置换
    idx = list(range(m))
    rng.shuffle(idx)
    return [U[i] for i in idx]


def _matmul(U, B):
    m = len(U)
    dim = len(B[0])
    return [[sum(U[i][k] * B[k][j] for k in range(m)) for j in range(dim)] for i in range(m)]


def run_with_transform(B, a, M, kind, h=None, delta=0.99):
    """对给定（可能已被幺模变换的）基做 LLL 并按 kind 解码。"""
    n = len(a)
    t0 = time.perf_counter()
    L = lat.lll(B, delta=delta)
    ms = (time.perf_counter() - t0) * 1e3
    best = min(sum(x * x for x in row) for row in L)
    for row in L:
        for v in (row, [-x for x in row]):
            if kind == "augmented":
                if v[n] != 0:
                    continue
                x = routes.decode_binary(v[:n])
            else:
                if v[-1] != -h or v[n] != 0:
                    continue
                x = routes.decode_binary(v[:n])
            if x and sum(ai * xi for ai, xi in zip(a, x)) == M:
                return {"status": "success", "x": x, "ms": round(ms, 3), "min_norm2": best}
    return {"status": "not_found", "x": None, "ms": round(ms, 3), "min_norm2": best}


def experiment_restarts(a, M, C, kind, restarts=30, delta=0.99, h=1, seed=0):
    """基线 vs 随机幺模换基 + 重启。返回 (baseline, 汇总统计)。"""
    if kind == "augmented":
        B, _ = routes.build_augmented(a, M, C)
    else:
        B, _ = routes.build_kannan(a, M, C, h)
    base = run_with_transform(B, a, M, kind, h=h, delta=delta)
    rng = random.Random(seed)
    succ, times, first = 0, [], None
    for r in range(restarts):
        U = random_unimodular(len(B), rng)
        out = run_with_transform(_matmul(U, B), a, M, kind, h=h, delta=delta)
        times.append(out["ms"])
        if out["status"] == "success":
            succ += 1
            if first is None:
                first = r
    return base, {
        "restarts": restarts, "success": succ, "rate": round(succ / restarts, 3),
        "first_success_restart": first,
        "ms_min": round(min(times), 3) if times else None,
        "ms_max": round(max(times), 3) if times else None,
        "ms_median": round(sorted(times)[len(times) // 2], 3) if times else None,
    }


def experiment_delta(a, M, C, kind, deltas=(0.5, 0.75, 0.99), h=1):
    if kind == "augmented":
        B, _ = routes.build_augmented(a, M, C)
    else:
        B, _ = routes.build_kannan(a, M, C, h)
    out = []
    for d in deltas:
        r = run_with_transform(B, a, M, kind, h=h, delta=d)
        out.append({"delta": d, "status": r["status"], "min_norm2": r["min_norm2"], "ms": r["ms"]})
    return out
