"""make_instances.py —— 生成器（与求解器分离）

写出：
    data/instances_public.json   只有 (name, n, a, M)，求解器唯一输入
    data/ground_truth.json       独立算法（折半枚举）得到的解与解的个数，仅供报告核对
运行：python make_instances.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import instances

ROOT = Path(__file__).resolve().parent.parent


def main():
    (ROOT / "data").mkdir(exist_ok=True)
    instances.write_public(ROOT / "data/instances_public.json", instances.INSTANCES)
    gt = []
    for it in instances.INSTANCES:
        t0 = time.perf_counter()
        cnt, x = instances.solve_mitm_count(it["a"], it["M"])
        gt.append({
            "name": it["name"], "n": it["n"],
            "solutions_found": cnt, "one_solution": x,
            "mitm_ms": round((time.perf_counter() - t0) * 1e3, 3),
            "sum_a": sum(it["a"]), "2M_minus_sum_a": 2 * it["M"] - sum(it["a"]),
            "density": round(instances.density(it["a"]), 4),
            "M_over_sum": round(it["M"] / sum(it["a"]), 4),
        })
        print(f"[{it['name']}] 解数={cnt} 第一个解={x} sum(a)={sum(it['a'])} 密度={instances.density(it['a']):.3f}")
    with open(ROOT / "data/ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(gt, f, ensure_ascii=False, indent=2)
    print("写出 data/instances_public.json 与 data/ground_truth.json")


if __name__ == "__main__":
    main()
