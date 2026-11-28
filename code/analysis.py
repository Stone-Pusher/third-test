"""analysis.py —— 参数诊断（不参与求解，只用于解释实验结果）

给出每个配置的格秩、环境维数、协体积、Gaussian heuristic 最短向量估计、
以及"目标向量相对格的比例" rho = |target| / det^(1/rank)。
rho 远小于 1 才有希望被 LLL 找到；接近或大于 1 时近似 CVP 基本无望。
"""
from __future__ import annotations

import math

import lattice as lat
import routes


def det_S(a, M, C):
    """det S = 2^(n-1) C (2M - sum a)，用于检查秩降。"""
    n = len(a)
    return 2 ** (n - 1) * C * (2 * M - sum(a))


def config(a, M, route, C=1, h=1):
    n = len(a)
    if route == "direct_cvp":
        B, u = routes.build_direct(a, M, C)
        tgt = math.sqrt(n)
        tgt_desc = "sqrt(n)"
    elif route == "augmented_svp":
        B, u = routes.build_augmented(a, M, C)
        tgt = math.sqrt(n)
        tgt_desc = "sqrt(n)"
    elif route == "kannan":
        B, u = routes.build_kannan(a, M, C, h)
        tgt = math.sqrt(n + h * h)
        tgt_desc = f"sqrt(n+h^2), h={h}"
    else:
        raise ValueError(route)
    r = lat.rank(B)
    co = lat.covolume(B)
    gh = lat.gh_lambda1(B)
    return {
        "route": route, "C": C, "h": h if route == "kannan" else None,
        "shape": f"{len(B)}x{len(B[0])}", "rank": r, "ambient": len(B[0]),
        "covol": co, "log2_covol": round(math.log2(co), 3) if co > 0 else None,
        "gh_lambda1": round(gh, 4), "target_norm": round(tgt, 4),
        "rho": round(tgt / gh, 4) if gh > 0 else None,
        "rho_vs_det": round(tgt / co ** (1.0 / r), 4) if co > 0 and r else None,
        "target": tgt_desc,
    }


def table(a, M, Cs=(1, 4, 16), hs=(1, 2, 4, 8)):
    rows = []
    for C in Cs:
        rows.append(config(a, M, "direct_cvp", C))
        rows.append(config(a, M, "augmented_svp", C))
        for h in hs:
            rows.append(config(a, M, "kannan", C, h))
    return rows
