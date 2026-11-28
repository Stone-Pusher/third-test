"""
lattice.py —— 格运算接口

LLL 用 python-flint，最近向量用 fpylll，秩、协体积、精确 CVP 用 SageMath。
这里不实现任何线性代数过程，只做数组与库对象之间的转换。

约定：向量是行，基矩阵 B 的第 i 行是第 i 个基向量。
"""
from __future__ import annotations

import math

from flint import fmpz_mat
from fpylll import CVP, IntegerMatrix
from sage.all import Matrix, ZZ, vector
from sage.modules.free_module_integer import IntegerLattice


def _flint(B):
    return fmpz_mat([[int(x) for x in row] for row in B])


def _rows(M):
    return [[int(M[i, j]) for j in range(M.ncols())] for i in range(M.nrows())]


# ----------------------------------------------------------------------------
# LLL
# ----------------------------------------------------------------------------
def lll(B, delta=0.99, eta=0.51):
    """LLL 约化后的基。delta 越接近 1 质量越好、越慢。"""
    return _rows(_flint(B).lll(delta=delta, eta=eta))


# ----------------------------------------------------------------------------
# 秩 / 协体积 / 判据
# ----------------------------------------------------------------------------
def rank(B):
    return int(_flint(B).rank())


def ambient_dim(B):
    return len(B[0]) if B else 0


def covolume(B):
    """协体积 sqrt(det(B B^T))；秩亏时为 0。"""
    M = _flint(B)
    d = int((M * M.transpose()).det())
    return math.sqrt(d) if d > 0 else 0.0


def gh_lambda1(B):
    """Gaussian heuristic 的典型最短向量长度。"""
    r = rank(B)
    co = covolume(B)
    if r == 0 or co <= 0:
        return 0.0
    return math.sqrt(r / (2 * math.pi * math.e)) * co ** (1.0 / r)


def rho(B, v):
    """造格判据：|v| / det^(1/rank)。远小于 1 才有希望被 LLL 找到。"""
    r = rank(B)
    co = covolume(B)
    if r == 0 or co <= 0:
        return float("inf")
    return math.sqrt(sum(x * x for x in v)) / co ** (1.0 / r)


# ----------------------------------------------------------------------------
# CVP
# ----------------------------------------------------------------------------
def closest_vector(B, target):
    """最近平面（nearest plane）CVP，调 fpylll。返回 (point, dist2)。"""
    A = IntegerMatrix.from_matrix([[int(x) for x in row] for row in B])
    p = [int(x) for x in CVP.closest_vector(A, [int(x) for x in target])]
    return p, sum((p[k] - target[k]) ** 2 for k in range(len(target)))


def exact_cvp(B, target):
    """精确 CVP，调 SageMath 的 IntegerLattice.closest_vector。返回 (dist2, point)。"""
    L = IntegerLattice(Matrix(ZZ, B))
    p = [int(x) for x in L.closest_vector(vector(ZZ, [int(x) for x in target]))]
    return sum((p[k] - target[k]) ** 2 for k in range(len(target))), p
