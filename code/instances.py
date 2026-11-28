"""
instances.py —— 实例生成、独立校验、公开数据/答案的分离

设计原则（考核文档要求"生成器与求解器应分离"）：
  * 求解器只读 data/instances_public.json（只有 a 与 M）。
  * 真解 / 解的数量写在 data/ground_truth.json，只给报告与单元测试用，
    绝不进入求解流程。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

# 考核文档给定的两个实例
INSTANCE_A = {"name": "A", "n": 5, "a": [68, 43, 85, 53, 111], "M": 121}
INSTANCE_B = {
    "name": "B",
    "n": 24,
    "a": [2904, 2469, 1709, 1072, 2557, 2678, 3831, 1312, 2131, 1505, 2642, 3049,
          1555, 3421, 3948, 2178, 1801, 2368, 2980, 3476, 3967, 2375, 3424, 3519],
    "M": 19168,
}
INSTANCES = [INSTANCE_A, INSTANCE_B]


def density(a):
    """论文式 (5) 的密度：n / log2(max a)。>1 属于 LLL 难以处理的区间。"""
    import math
    return len(a) / math.log2(max(a))


def ones_ratio(a, M):
    """(M / sum a) 只是"1 的比例"的粗估；真比例要解出来才知道。"""
    return M / sum(a)


def verify(a, M, x):
    """唯一有效的验收标准：x 是二进制向量且 a·x = M。"""
    return len(x) == len(a) and all(v in (0, 1) for v in x) and sum(ai * xi for ai, xi in zip(a, x)) == M


def solve_mitm_count(a, M, limit=1_000_000):
    """独立算法（折半枚举）统计解的个数，并返回一个解。

    这是"验证实例确实有解"的手段，不属于三种格路线，仅用于报告中的对照说明。
    """
    n = len(a)
    h = n // 2
    left, right = a[:h], a[h:]

    def enum(arr):
        out = {}
        for mask in range(1 << len(arr)):
            s = 0
            for i in range(len(arr)):
                if mask >> i & 1:
                    s += arr[i]
            out.setdefault(s, []).append(mask)
        return out

    L, R = enum(left), enum(right)
    cnt = 0
    one = None
    for s, masks in L.items():
        t = M - s
        if t in R:
            cnt += len(masks) * len(R[t])
            if one is None:
                m1, m2 = masks[0], R[t][0]
                x = [(m1 >> i) & 1 for i in range(len(left))] + [(m2 >> i) & 1 for i in range(len(right))]
                one = x
            if cnt > limit:
                break
    return cnt, one


def make_random_instance(n, bits, ones_frac=0.5, rng=None):
    """论文式生成：随机取 n 个 bits 位正整数，随机取约 ones_frac*n 个 1 的解，M = a·x。"""
    rng = rng or random.Random()
    a = [rng.randrange(2 ** (bits - 1), 2 ** bits) for _ in range(n)]
    k = max(1, int(round(ones_frac * n)))
    idx = rng.sample(range(n), k)
    x = [0] * n
    for i in idx:
        x[i] = 1
    M = sum(ai * xi for ai, xi in zip(a, x))
    return {"name": f"R{n}_{bits}", "n": n, "a": a, "M": M, "x": x}


def write_public(path, instances):
    """只写公开部分（a, M），求解器读这个文件。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([{k: v for k, v in it.items() if k in ("name", "n", "a", "M")} for it in instances],
                  f, ensure_ascii=False, indent=2)


def read_public(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
