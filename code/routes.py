"""
routes.py —— 三种格构造：直接 CVP、增广短向量、Kannan 嵌入

所有函数只接收公开输入 (a, M) 与参数 (C, h, delta)，不接收任何真解。
返回结构化的实验记录，便于直接写入 JSON/CSV。

记号（行基）：
    R   = [ 2I_n | C a ]            n x (n+1)      秩 n，环境维数 n+1
    u   = ( 1_n , C M )             目标向量
    S   = [ R ; u ]                 (n+1) x (n+1)  秩通常 n+1，环境维数 n+1
    E_h = [ R 0 ; u h ]             (n+1) x (n+2)  秩通常 n+1，环境维数 n+2
"""
from __future__ import annotations

import random
import time

import lattice as lat


# ----------------------------------------------------------------------------
# 构造
# ----------------------------------------------------------------------------
def build_direct(a, M, C):
    n = len(a)
    R = [[2 if i == j else 0 for j in range(n)] + [C * a[i]] for i in range(n)]
    u = [1] * n + [C * M]
    return R, u


def build_augmented(a, M, C):
    R, u = build_direct(a, M, C)
    return R + [u], u


def build_kannan(a, M, C, h):
    R, u = build_direct(a, M, C)
    E = [row + [0] for row in R]
    E.append(u + [h])
    return E, u


# ----------------------------------------------------------------------------
# 解码
# ----------------------------------------------------------------------------
def decode_binary(v):
    """前 n 个坐标都是 ±1 时，x_i = (v_i + 1) / 2；否则返回 None。"""
    n = len(v)
    if any(abs(v[i]) != 1 for i in range(n)):
        return None
    return [(v[i] + 1) // 2 for i in range(n)]


def _stats(B):
    return {
        "shape": [len(B), len(B[0])],
        "rank": lat.rank(B),
        "ambient": lat.ambient_dim(B),
        "covol": round(lat.covolume(B), 6),
    }


def _permute_rows(B, rng, k=1):
    """随机置换基行（幺模操作，格不变）。返回 (新基, idx)，idx[i] 是新第 i 行来自原第几行。"""
    idx = list(range(len(B)))
    for _ in range(k):
        rng.shuffle(idx)
    return [B[i] for i in idx], idx


# ----------------------------------------------------------------------------
# 路线 1：直接 CVP（LLL + 最近向量）
# ----------------------------------------------------------------------------
def run_direct(a, M, C, delta=0.99, perm=0, seed=0, exact=False):
    n = len(a)
    R, u = build_direct(a, M, C)
    if perm:
        B = _permute_rows(R, random.Random(seed), perm)[0]
    else:
        B = R
    t0 = time.perf_counter()
    L = lat.lll(B, delta=delta)
    t_lll = time.perf_counter() - t0
    t1 = time.perf_counter()
    point, dist2 = lat.closest_vector(L, u)
    total = time.perf_counter() - t1
    rec = {
        "route": "direct_cvp", "C": C, "h": None, "delta": delta,
        "lll_ms": round(t_lll * 1e3, 3), "total_ms": round((t_lll + total) * 1e3, 3),
        "dist2": float(dist2), "target_dist2_n": n,
        "found": None, "status": "not_found", "note": "",
    }
    rec.update(_stats(R))
    if dist2 == n:
        # 距离达到下界 n 时，前 n 个坐标只能是 (1-2z_i)，取半即 z；仍一律回代原方程
        z = [p // 2 for p in point[:n]] if all(p % 2 == 0 for p in point[:n]) else []
        if len(z) == n and all(zz in (0, 1) for zz in z) \
                and sum(ai * xi for ai, xi in zip(a, z)) == M:
            rec["found"] = z
            rec["status"] = "success"
        else:
            rec["status"] = "decode_failed"
            rec["note"] = "距离达到 n 但系数回代失败"
    else:
        rec["note"] = f"最近平面距离 {float(dist2):.3f} > n={n}，目标不是该格的最近向量"
    if exact:
        te = time.perf_counter()
        res = lat.exact_cvp(L, u)
        rec["exact_cvp_ms"] = round((time.perf_counter() - te) * 1e3, 3)
        rec["exact_dist2"] = float(res[0])
        rec["exact_status"] = "ok"
    rec["x"] = rec.pop("found")
    return rec


# ----------------------------------------------------------------------------
# 路线 2：增广短向量（扫 LLL 输出行及其相反数）
# ----------------------------------------------------------------------------
def run_augmented(a, M, C, delta=0.99, perm=0, seed=0):
    n = len(a)
    S, _ = build_augmented(a, M, C)
    B = _permute_rows(S, random.Random(seed), perm)[0] if perm else S
    t0 = time.perf_counter()
    L = lat.lll(B, delta=delta)
    t_lll = time.perf_counter() - t0
    best = None
    found = None
    checked = 0
    for row in L:
        for v in (row, [-x for x in row]):
            checked += 1
            nv = sum(x * x for x in v)
            if best is None or nv < best[0]:
                best = (nv, v)
            if v[n] != 0:          # C(a^T z - M) 必须为 0
                continue
            x = decode_binary(v[:n])
            if x is None:
                continue
            if sum(ai * xi for ai, xi in zip(a, x)) == M:
                found = x
                break
        if found:
            break
    rec = {
        "route": "augmented_svp", "C": C, "h": None, "delta": delta,
        "lll_ms": round(t_lll * 1e3, 3), "total_ms": round(t_lll * 1e3, 3),
        "candidates_checked": checked,
        "min_row_norm2": best[0] if best else None,
        "target_norm2_n": n,
        "x": found, "status": "success" if found else "not_found",
        "note": "" if found else "LLL 输出基中没有满足(末位=0, 前 n 位=±1)的行",
    }
    rec.update(_stats(S))
    return rec


# ----------------------------------------------------------------------------
# 路线 3：Kannan 嵌入
# ----------------------------------------------------------------------------
def run_kannan(a, M, C, h, delta=0.99, perm=0, seed=0):
    n = len(a)
    E, _ = build_kannan(a, M, C, h)
    B = _permute_rows(E, random.Random(seed), perm)[0] if perm else E
    t0 = time.perf_counter()
    L = lat.lll(B, delta=delta)
    t_lll = time.perf_counter() - t0
    found = None
    checked = 0
    best = None
    hit = None
    for row in L:
        for v in (row, [-x for x in row]):
            checked += 1
            nv = sum(x * x for x in v)
            if best is None or nv < best:
                best = nv
            if v[-1] != -h:
                continue
            if v[n] != 0:
                continue
            x = decode_binary(v[:n])
            if x is None:
                continue
            if sum(ai * xi for ai, xi in zip(a, x)) == M:
                found = x
                hit = nv
                break
        if found:
            break
    rec = {
        "route": "kannan", "C": C, "h": h, "delta": delta,
        "lll_ms": round(t_lll * 1e3, 3), "total_ms": round(t_lll * 1e3, 3),
        "candidates_checked": checked,
        "min_row_norm2": best,
        "target_norm2": n + h * h,
        "found_norm2": hit,
        "x": found, "status": "success" if found else "not_found",
        "note": "" if found else "LLL 输出中没有(末位=-h, 残差=0, 前 n 位=±1)的向量",
    }
    rec.update(_stats(E))
    return rec
