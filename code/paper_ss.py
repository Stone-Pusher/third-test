"""
paper_ss.py —— 论文第 10–12 节"商余两列"构造的复现

核心恒等式：
    a_i = s_i + p_i r，  M = m + p_0 r，  0 <= s_i, m < r
    a·x = M  <=>  存在整数 k 使  s·x = k r + m 且 p·x = p_0 - k
k 就是"进位"。LLL 只知道左边两列，所以 k 必须先猜出来填进目标行。
"""
from __future__ import annotations

import time

import lattice as lat


def bitlen(x):
    return int(x).bit_length()


def choose_r(a, frac=0.65):
    """论文经验值：r 的比特数约为元素比特数的 65%；取 r = 2^b - 1（与第 12 节 r=15 一致）。"""
    bits = bitlen(max(a))
    b = max(2, int(bits * frac))
    return (1 << b) - 1, b


def split(a, M, r):
    s = [x % r for x in a]
    p = [x // r for x in a]
    return s, p, M % r, M // r


def guess_k(s, r, ones_frac=0.5):
    """论文式 (9)：k ≈ ratio * sum(s_i) / r。只用公开数据。"""
    return int(ones_frac * sum(s) / r)


def build_matrix(s, p, m, p0, k, c, r):
    n = len(s)
    B = []
    for i in range(n):
        row = [2 if i == j else 0 for j in range(n)]
        B.append(row + [c * s[i], c * p[i], 0])
    B.append([1] * n + [c * (k * r + m), c * (p0 - k), 1])
    return B


def decode(v, a, M):
    """判据 (15)：末位 ±1、两个数据列为 0、前 n 位为 ±1；再回代原方程。"""
    n = len(a)
    if abs(v[-1]) != 1:
        return None, "末位不是 ±1"
    if v[-1] == 1:                     # 统一翻转到末位 -1
        v = [-x for x in v]
    if v[n] != 0 or v[n + 1] != 0:
        return None, "数据列不为 0"
    if any(abs(v[i]) != 1 for i in range(n)):
        return None, "前 n 位不是 ±1"
    x = [(v[i] + 1) // 2 for i in range(n)]
    if sum(ai * xi for ai, xi in zip(a, x)) != M:
        return None, "回代失败"
    return x, "ok"


def solve(a, M, r=None, c=1111, ones_frac=0.5, window=3, delta=0.99):
    """扫描 k ∈ [k0-window, k0+window]。返回一次完整实验记录。"""
    if r is None:
        r, rbits = choose_r(a)
    else:
        rbits = bitlen(r)
    s, p, m, p0 = split(a, M, r)
    k0 = guess_k(s, r, ones_frac)
    rec = {
        "route": "paper_two_column", "C": c, "h": None, "delta": delta,
        "r": r, "r_bits": rbits, "k_guess": k0, "k_tried": [],
        "status": "not_found", "x": None, "note": "",
        "shape": [len(a) + 1, len(a) + 3],
        "rank": None, "ambient": len(a) + 3, "lll_ms": 0.0, "total_ms": 0.0,
    }
    for k in range(k0 - window, k0 + window + 1):
        B = build_matrix(s, p, m, p0, k, c, r)
        rec["rank"] = lat.rank(B)
        _t = time.perf_counter()
        L = lat.lll(B, delta=delta)
        rec["lll_ms"] = round(rec["lll_ms"] + (time.perf_counter() - _t) * 1e3, 3)
        rec["total_ms"] = rec["lll_ms"]
        rec["k_tried"].append(k)
        for row in L:
            for v in (row, [-x for x in row]):
                x, why = decode(v, a, M)
                if x:
                    rec.update({"status": "success", "x": x, "k_true": k,
                                "note": f"k={k} 命中", "last_row": B[-1],
                                "lll_rows": L})
                    return rec
    rec["note"] = f"k 的 {len(rec['k_tried'])} 个候选全部失败"
    return rec


def section12_repro():
    """复现论文第 12 节的矩阵（n=5, a=(68,43,85,53,111), M=121, r=15, c=1111）。"""
    a, M = [68, 43, 85, 53, 111], 121
    r, c = 15, 1111
    s, p, m, p0 = split(a, M, r)
    out = {"a": a, "M": M, "r": r, "c": c, "s": s, "p": p, "m": m, "p0": p0,
           "k_true": None}
    # 真进位：直接用真解算（仅用于核对论文打印件）
    x_true = [1, 0, 0, 1, 0]
    k_true = (sum(si * xi for si, xi in zip(s, x_true)) - m) // r
    out["k_true"] = k_true
    out["matrix"] = build_matrix(s, p, m, p0, k_true, c, r)
    out["paper_print"] = [[2, 0, 0, 0, 0, 8888, 4444, 0],
                          [0, 2, 0, 0, 0, 14443, 2222, 0],
                          [0, 0, 2, 0, 0, 11110, 5555, 0],
                          [0, 0, 0, 2, 0, 8888, 3333, 0],
                          [0, 0, 0, 0, 2, 6666, 7777, 0],
                          [1, 1, 1, 1, 1, 11111, 17776, 7777]]
    L = lat.lll(out["matrix"])
    out["lll_rows"] = L
    for row in L:
        x, why = decode(row, a, M)
        if x:
            out["decoded"] = x
            out["decoded_row"] = row
            break
    return out
