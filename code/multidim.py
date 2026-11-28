"""
multidim.py —— 直接 CVP 与 Kannan 构造到多维子集和的推广

    A x = t,  A ∈ Z^{d x n},  t ∈ Z^d,  x ∈ {0,1}^n

    R_A = [ 2I_n | C_1 A_1 | ... | C_d A_d ]   n x (n+d)     秩 n，环境维数 n+d
    u_A = ( 1_n , C_1 t_1, ..., C_d t_d )
    则 z^T R_A - u_A = ( 2z - 1_n , (C_j (A_j z - t_j))_j )

    E_{A,h} = [ R_A 0 ; u_A h ]                (n+1) x (n+d+1)  秩 n+1，环境维数 n+d+1

权重 C_j 的作用：第 j 个约束的残差被放大 C_j 倍，等于把"第 j 个等式必须严格成立"
这一要求变成更大的距离代价。若各 C_j 差别很大，格在一个方向上被拉长，
最近向量会优先满足权重大（贵）的那个约束 —— 这与主实验里的单个 C 是同一件事。
"""
from __future__ import annotations

import time

import lattice as lat


def build_direct_md(A, t, weights=None):
    d, n = len(A), len(A[0])
    if weights is None:
        weights = [1] * d
    R = [[2 if i == j else 0 for j in range(n)] + [weights[j] * A[j][i] for j in range(d)]
         for i in range(n)]
    u = [1] * n + [weights[j] * t[j] for j in range(d)]
    return R, u


def build_kannan_md(A, t, weights=None, h=1):
    R, u = build_direct_md(A, t, weights)
    return [row + [0] for row in R] + [u + [h]], u


def decode_md(v, A, t, h=None):
    """v 的前 n 位必须为 ±1；若给了 h，则还要求末位 = ∓h、残差全 0。"""
    n = len(A[0])
    d = len(A)
    if h is not None:
        if abs(v[-1]) != h:
            return None, "末位不是 ±h"
        if v[-1] == h:
            v = [-x for x in v]
        v = v[:n] + v[n:n + d]          # 去掉末位
    else:
        v = v[:n + d]
    if any(abs(v[i]) != 1 for i in range(n)):
        return None, "前 n 位不是 ±1"
    if any(v[n + j] != 0 for j in range(d)):
        return None, "残差列不为 0"
    x = [(v[i] + 1) // 2 for i in range(n)]
    for j in range(d):
        if sum(A[j][i] * x[i] for i in range(n)) != t[j]:
            return None, f"第 {j} 个方程回代失败"
    return x, "ok"


def run_direct_md(A, t, weights=None, delta=0.99):
    n = len(A[0])
    R, u = build_direct_md(A, t, weights)
    t0 = time.perf_counter()
    L = lat.lll(R, delta=delta)
    t_lll = time.perf_counter() - t0
    point, dist2 = lat.closest_vector(L, u)
    z = [p // 2 for p in point[:n]] if all(p % 2 == 0 for p in point[:n]) else []
    rec = {"route": "direct_cvp_md", "weights": weights or [1] * len(A),
           "shape": [len(R), len(R[0])], "rank": lat.rank(R), "ambient": len(R[0]),
           "lll_ms": round(t_lll * 1e3, 3), "dist2": float(dist2), "target_dist2_n": n}
    if dist2 == n and len(z) == n and all(zz in (0, 1) for zz in z):
        x = z
        ok = all(sum(A[j][i] * x[i] for i in range(n)) == t[j] for j in range(len(A)))
        rec["status"] = "success" if ok else "decode_failed"
        rec["x"] = x if ok else None
    else:
        rec["status"] = "not_found"
        rec["x"] = None
    return rec


def run_kannan_md(A, t, weights=None, h=1, delta=0.99):
    n = len(A[0])
    E, _ = build_kannan_md(A, t, weights, h)
    t0 = time.perf_counter()
    L = lat.lll(E, delta=delta)
    t_lll = time.perf_counter() - t0
    rec = {"route": "kannan_md", "weights": weights or [1] * len(A),
           "h": h, "shape": [len(E), len(E[0])], "rank": lat.rank(E), "ambient": len(E[0]),
           "lll_ms": round(t_lll * 1e3, 3), "target_norm2": n + h * h,
           "min_row_norm2": min(sum(x * x for x in row) for row in L)}
    for row in L:
        for v in (row, [-x for x in row]):
            x, why = decode_md(v, A, t, h=h)
            if x:
                rec.update({"status": "success", "x": x})
                return rec
    rec.update({"status": "not_found", "x": None})
    return rec
