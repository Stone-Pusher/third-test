"""supplementary.py —— 补充实验：随机实例上的失败分布 + 基调整的真实触发场景

考核要求的两个实例 A/B 都被三条路线解出来了，这只能说明"这两个实例不难"，
不能说明"三条路线都好"。为了如实记录失败，这里按论文第 13 节的方式生成
随机实例（n=30，元素 bits=30/35，解向量约 50% 个 1，密度≈1.0/0.86），
统计每条路线在同一个实例上是否命中，并挑出一个"基线失败"的实例，
用来做基调整实验（症状 → 修改 → 效果）。
"""
from __future__ import annotations

import random

import basis_adjust
import instances
import routes


def gen_suite(n=30, bits_list=(30, 35), per_bits=6, seed=2026):
    rng = random.Random(seed)
    suite = []
    for bits in bits_list:
        for k in range(per_bits):
            inst = instances.make_random_instance(n, bits, 0.5, rng)
            inst["name"] = f"S{n}_{bits}_{k}"
            inst["bits"] = bits
            suite.append(inst)
    return suite


def run_suite(suite):
    rows = []
    for inst in suite:
        a, M = inst["a"], inst["M"]
        for C in (1, 4, 16):
            r = routes.run_direct(a, M, C)
            rows.append({**r, "instance": inst["name"], "n": len(a), "density": round(instances.density(a), 3)})
            r = routes.run_augmented(a, M, C)
            rows.append({**r, "instance": inst["name"], "n": len(a), "density": round(instances.density(a), 3)})
            for h in (1, 2, 4, 8):
                r = routes.run_kannan(a, M, C, h)
                rows.append({**r, "instance": inst["name"], "n": len(a), "density": round(instances.density(a), 3)})
    return rows


def summarize(rows):
    """按 (bits, route, C, h) 汇总成功率。"""
    agg = {}
    for r in rows:
        key = (r["instance"].split("_")[1], r["route"], r["C"], r["h"])
        d = agg.setdefault(key, {"succ": 0, "tot": 0})
        d["tot"] += 1
        d["succ"] += 1 if r["status"] == "success" else 0
    out = []
    for (bits, route, C, h), d in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3] or 0)):
        out.append({"bits": int(bits), "route": route, "C": C, "h": h,
                    "succ": d["succ"], "tot": d["tot"], "rate": round(d["succ"] / d["tot"], 3)})
    return out


def adjustment_case(rows, suite):
    """挑第一个"增广构造 C=1 失败"的实例，做基调整对比。"""
    bad = next((r for r in rows if r["route"] == "augmented_svp" and r["C"] == 1 and r["status"] != "success"), None)
    if bad is None:
        return None
    inst = next(s for s in suite if s["name"] == bad["instance"])
    a, M = inst["a"], inst["M"]
    out = {"instance": inst["name"], "n": len(a), "bits": inst.get("bits"),
           "baseline": bad, "trials": []}
    # 1) 幺模换基 + 重启
    base, summ = basis_adjust.experiment_restarts(a, M, 1, "augmented", restarts=30, seed=7)
    out["unimodular"] = {"baseline": base, **summ}
    # 2) delta 扫描
    out["delta_sweep"] = basis_adjust.experiment_delta(a, M, 1, "augmented")
    # 3) C 扫描（改变格与度量）
    for C in (1, 4, 16, 64, 256):
        r = routes.run_augmented(a, M, C)
        out["trials"].append({"op": "C", "value": C, "status": r["status"], "min_norm2": r["min_row_norm2"]})
    # 4) 同一实例上换成 Kannan（嵌入，改变格维数与目标长度）
    for h in (1, 2, 4):
        r = routes.run_kannan(a, M, 1, h)
        out["trials"].append({"op": "h", "value": h, "status": r["status"], "min_norm2": r["min_row_norm2"]})
    return out
