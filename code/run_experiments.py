"""run_experiments.py —— 各组实验与诊断，结果写 out/

用法：
    python make_instances.py        # 先生成公开实例（生成器）
    python run_experiments.py       # 三条路线、论文两列、基调整、多维、补充实验（求解器）

输出：
    out/results.json    完整记录（含失败、参数、矩阵形状、候选校验、耗时、诊断量）
    out/results.csv     扁平表，便于用 Excel / pandas 复核
    out/summary.md      人读的汇总表
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import analysis
import basis_adjust
import instances
import lattice as lat
import multidim
import paper_ss
import routes
import supplementary

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"

CS = (1, 4, 16)
HS = (1, 2, 4, 8)


def flat(inst, rec):
    return {
        "instance": inst,
        "route": rec.get("route"),
        "C": rec.get("C"),
        "h": rec.get("h"),
        "r": rec.get("r"),
        "k_guess": rec.get("k_guess"),
        "k_true": rec.get("k_true"),
        "delta": rec.get("delta"),
        "shape": "x".join(str(x) for x in rec.get("shape", [])) if rec.get("shape") else "",
        "rank": rec.get("rank"),
        "ambient": rec.get("ambient"),
        "status": rec.get("status"),
        "dist2": rec.get("dist2") if rec.get("dist2") is not None else rec.get("min_row_norm2"),
        "target_norm2": rec.get("target_dist2_n") or rec.get("target_norm2") or rec.get("target_norm2_n"),
        "candidates": rec.get("candidates_checked"),
        "lll_ms": rec.get("lll_ms"),
        "total_ms": rec.get("total_ms"),
        "solution": "".join(str(b) for b in rec["x"]) if rec.get("x") else "",
        "note": (rec.get("note") or "").replace("\n", " "),
    }


def main():
    OUT.mkdir(exist_ok=True)
    # 预热：fpylll 的首次调用要装载库并初始化，先跑一次小规模，否则第一个配置的耗时会被高估
    lat.closest_vector(lat.lll([[2, 0, 0, 4], [0, 2, 0, 6]]), [1, 1, 10])
    pubs = instances.read_public(ROOT / "data/instances_public.json") if (ROOT / "data/instances_public.json").exists() else instances.INSTANCES
    results = {"direct": [], "augmented": [], "kannan": [], "paper": [], "basis_adjust": [], "multidim": [], "diagnostics": {}}
    t_start = time.perf_counter()

    for it in pubs:
        name, a, M, n = it["name"], it["a"], it["M"], len(it["a"])
        print(f"=== 实例 {name} (n={n}) ===")
        # 1. 直接 CVP
        for C in CS:
            rec = routes.run_direct(a, M, C, exact=(n <= 8))
            rec["instance"] = name
            results["direct"].append(rec)
            print(f"  direct C={C:<3} -> {rec['status']:<10} dist2={rec['dist2']:<8} {rec['total_ms']} ms")
        # 2. 增广短向量
        for C in CS:
            rec = routes.run_augmented(a, M, C)
            rec["instance"] = name
            results["augmented"].append(rec)
            print(f"  aug    C={C:<3} -> {rec['status']:<10} min|v|^2={rec['min_row_norm2']:<8} {rec['total_ms']} ms")
        # 3. Kannan
        for C in CS:
            for h in HS:
                rec = routes.run_kannan(a, M, C, h)
                rec["instance"] = name
                results["kannan"].append(rec)
                print(f"  kannan C={C:<3} h={h:<2} -> {rec['status']:<10} min|v|^2={rec['min_row_norm2']:<8} {rec['total_ms']} ms")
        # 4. 论文商余两列（含进位窗口对比）
        for w, tag in ((3, "window3"), (0, "window0")):
            rec = paper_ss.solve(a, M, window=w)
            rec["instance"] = name
            rec["window"] = w
            rec["tag"] = tag
            results["paper"].append(rec)
            print(f"  paper  r={rec['r']:<4} k0={rec['k_guess']:<3} window={w} -> {rec['status']}")

    # 5. 基/嵌入调整（在 C=1 的增广与 Kannan 上，两个实例都做）
    for it in pubs:
        name, a, M = it["name"], it["a"], it["M"]
        for kind in ("augmented", "kannan"):
            base, summ = basis_adjust.experiment_restarts(a, M, 1, kind, restarts=30, seed=12345)
            row = {"instance": name, "kind": kind, "baseline": base, **summ}
            results["basis_adjust"].append(row)
            print(f"  [adjust] {name} {kind}: 基线={base['status']} 重启成功率={summ['success']}/{summ['restarts']}")
        for kind in ("augmented", "kannan"):
            ds = basis_adjust.experiment_delta(a, M, 1, kind)
            results["basis_adjust"].append({"instance": name, "kind": kind, "delta_sweep": ds})
            print(f"  [adjust] {name} {kind} delta: " + ", ".join(f"{d['delta']}:{d['status']}" for d in ds))

    # 6. 多维推广（小规模，d=2、d=3）
    md = multidim_demo()
    results["multidim"] = md
    for row in md:
        print(f"  [multidim] d={row['d']} n={row['n']} weights={row['weights']} {row['route']} -> {row['status']}")

    # 7. 补充实验：随机实例上的失败分布 + 基调整真实案例
    suite = supplementary.gen_suite()
    srows = supplementary.run_suite(suite)
    results["supplementary"] = {"rows": srows, "summary": supplementary.summarize(srows)}
    adj = supplementary.adjustment_case(srows, suite)
    results["supplementary"]["adjustment_case"] = adj
    print(f"  [supp] 随机实例 {len(suite)} 个，实验 {len(srows)} 条；调整案例={adj['instance'] if adj else None}")

    # 8. 诊断表
    for it in pubs:
        results["diagnostics"][it["name"]] = analysis.table(it["a"], it["M"])
        results["diagnostics"][it["name"] + "_detS"] = {str(C): analysis.det_S(it["a"], it["M"], C) for C in CS}

    with open(OUT / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)

    rows = []
    for key in ("direct", "augmented", "kannan", "paper"):
        for rec in results[key]:
            rows.append(flat(rec.get("instance", "?"), rec))
    # 补充实验也进 CSV
    for rec in results["supplementary"]["rows"]:
        rows.append(flat(rec["instance"], rec))
    with open(OUT / "results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    write_summary(results, pubs)
    print(f"\n全部完成，用时 {time.perf_counter() - t_start:.2f}s；结果在 out/")


def multidim_demo():
    """多维推广的小规模验证：d=2、3，规模 12/14，多位生成，含权重对比。"""
    import random
    from instances import make_random_instance, verify

    rows = []
    for (n, d, seed) in ((12, 2, 7), (14, 3, 11)):
        rng = random.Random(seed)
        base = make_random_instance(n, 12, 0.5, rng)
        x_true = base["x"]
        A = [[rng.randrange(2 ** 10, 2 ** 12) for _ in range(n)] for _ in range(d)]
        t = [sum(A[j][i] * x_true[i] for i in range(n)) for j in range(d)]
        for weights in ([1] * d, [16] * d, [1] * (d - 1) + [16]):
            r1 = multidim.run_direct_md(A, t, weights)
            r1.update({"d": d, "n": n, "weights": weights, "route": "direct_cvp_md"})
            rows.append(r1)
            r2 = multidim.run_kannan_md(A, t, weights, h=1)
            r2.update({"d": d, "n": n, "weights": weights, "route": "kannan_md"})
            rows.append(r2)
    return rows


def write_summary(res, pubs):
    L = ["# 实验汇总（自动生成）", ""]
    for it in pubs:
        name = it["name"]
        L.append(f"## 实例 {name}：n={len(it['a'])}，M={it['M']}")
        L.append("")
        L.append("| 路线 | C | h | 格矩阵形状 | 秩 | 环境维数 | 状态 | 判据量 | 耗时(ms) |")
        L.append("|---|---:|---:|---|---:|---:|---|---:|---:|")
        for key in ("direct", "augmented", "kannan", "paper"):
            for rec in res[key]:
                if rec.get("instance") != name:
                    continue
                q = rec.get("dist2") if rec.get("dist2") is not None else rec.get("min_row_norm2")
                L.append(f"| {rec['route']} | {rec.get('C')} | {rec.get('h') or ''} | "
                         f"{rec.get('shape', ['', ''])[0]}x{rec.get('shape', ['', ''])[1]} | {rec.get('rank')} | "
                         f"{rec.get('ambient')} | {rec['status']} | {q} | {rec.get('total_ms', rec.get('lll_ms'))} |")
        L.append("")
    L.append("## 基/嵌入调整")
    L.append("")
    L.append("| 实例 | 路线 | 基线 | 30 次幺模重启成功率 | 首次成功 | 耗时中位数(ms) |")
    L.append("|---|---|---|---:|---:|---:|")
    for r in res["basis_adjust"]:
        if "restarts" in r:
            L.append(f"| {r['instance']} | {r['kind']} | {r['baseline']['status']} | {r['success']}/{r['restarts']} | "
                     f"{r['first_success_restart']} | {r['ms_median']} |")
    L.append("")
    L.append("## 多维推广")
    L.append("")
    L.append("| d | n | 权重 | 路线 | 形状 | 秩 | 环境维数 | 状态 |")
    L.append("|---:|---:|---|---|---|---:|---:|---|")
    for r in res["multidim"]:
        L.append(f"| {r['d']} | {r['n']} | {r['weights']} | {r['route']} | {r['shape'][0]}x{r['shape'][1]} | "
                 f"{r['rank']} | {r['ambient']} | {r['status']} |")
    sup = res.get("supplementary")
    if sup:
        L.append("")
        L.append("## 补充实验：随机实例（n=30，密度≈1.0 / 0.86）成功率")
        L.append("")
        L.append("| 元素比特 | 路线 | C | h | 成功/总数 | 成功率 |")
        L.append("|---:|---|---:|---:|---|---:|")
        for r in sup["summary"]:
            L.append(f"| {r['bits']} | {r['route']} | {r['C']} | {r['h'] or ''} | {r['succ']}/{r['tot']} | {r['rate']} |")
        adj = sup.get("adjustment_case")
        if adj:
            L.append("")
            L.append(f"### 基调整案例：{adj['instance']}（基线 {adj['baseline']['status']}）")
            L.append("")
            u = adj["unimodular"]
            L.append(f"- 随机幺模换基 30 次重启：成功 {u['success']}/{u['restarts']}，首次成功于第 {u['first_success_restart']} 次；"
                     f"耗时中位数 {u['ms_median']} ms")
            L.append("- delta 扫描：" + "，".join(f"δ={d['delta']}→{d['status']}(min|v|²={d['min_norm2']})" for d in adj["delta_sweep"]))
            L.append("- C / h 扫描：")
            L.append("")
            L.append(r"| 操作 | 取值 | 状态 | min\|v\|² |")
            L.append("|---|---:|---|---:|")
            for t in adj["trials"]:
                L.append(f"| {t['op']} | {t['value']} | {t['status']} | {t['min_norm2']} |")
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
