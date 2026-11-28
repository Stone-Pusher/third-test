# 第三次面试考核：子集和与格方法

李林锐　2026133054　Crypto

论文复现（Kolesnikov 1997）+ 同一子集和实例的三种格构造比较 + 向多维子集和推广。

## 运行

依赖 SageMath 10.9（自带 fpylll）与 python-flint，在 Sage 的 Python 环境里执行：

```bash
pip install python-flint
python code/make_instances.py && python code/run_experiments.py
```

本机是在 WSL 的 conda 环境 `sage` 里跑的，解释器为 `~/miniconda3/envs/sage/bin/python`。

产物：

| 文件 | 内容 |
|---|---|
| `out/results.json` | 每条实验的完整记录（参数、矩阵形状、秩、环境维数、候选、耗时、成败） |
| `out/results.csv` | 同一批记录的扁平表（实例/路线/C/h/LLL 参数/状态/校验/耗时） |
| `data/instances_public.json` | 求解器唯一输入：只有 `a` 与 `M` |
| `data/ground_truth.json` | 独立折半枚举得到的解与解的个数，只给报告核对用 |

`out/results.csv` 的 `candidates` 是判据点个数（增广与 Kannan 构造每行正、反各算一个候选，
所以 2 个候选就是第 1 行试完了），直接 CVP 没有基行候选，它的校验量是 `dist2`（最近向量的距离平方）。
`k_guess`、`k_true` 只有论文两列构造用得到，其余行为空。

## 目录

```
code/
  lattice.py          库的接口层：flint 的 LLL 与秩、fpylll 的最近向量、SageMath 的精确 CVP 与格体积
  instances.py        两个给定实例、随机实例生成、独立校验、折半枚举
  make_instances.py   生成器（只写公开数据 + 独立真值）
  routes.py           三种构造：直接 CVP / 增广短向量 / Kannan
  paper_ss.py         论文 §10–12 商余两列构造与进位猜测
  multidim.py         多维推广（d 个约束、可调权重）
  basis_adjust.py     幺模换基重启、delta 扫描
  supplementary.py    随机实例上的失败分布 + 基调整触发案例
  analysis.py         诊断量（秩、协体积、GH、rho）
  run_experiments.py  主程序：依次跑三条路线、论文两列、多维与补充实验，写 out/
report.md            考核报告（含全参数网格与论文 §12 逐字复现）
```

## 依赖

- SageMath 10.9（`IntegerLattice` 与 fpylll，实验在 WSL Ubuntu 的 conda 环境 `sage` 里跑）
- `python-flint` 0.9.0（LLL 与秩）
- Python 3.13（Sage 环境自带）
