# closure_scan：沿闭隙方向的 DFT 扫描

检验正文的主结论（三重态朝闭隙几何弛豫，E_T1 约为闭隙代价 U 的固定比例）在 UB3LYP/6-31G* 下是否成立。

## 做法

1. 从 DFT 优化好的 S0 几何读出碳骨架，在同一骨架上算 Hückel–SSH 的弛豫基态和最近闭隙点（与 `beyond_huckel/l2nearest.py` 相同的方法）。
2. 把模型给出的耦合变化换成键长变化 dR，让 DFT 几何沿 R(λ) = R_eq + λ·dR 移动（碳原子位置用最小二乘匹配键长，H 跟随所连的碳）。λ = 1 是模型的闭隙点。
3. 每个 λ 算 RKS 单重态、broken-symmetry 单重态（取较低者）和 UKS 三重态。
4. `analyse` 给出 DFT 和模型各自的 lam_c（S–T 间隔线性外推到零的位置）、U、r（三重态最低点在路径上的位置 / lam_c）、E_T1/U，以及 frac（这一个坐标拿到了全部三重态弛豫能的多少）。

## 文件

| 文件 | 内容 |
|---|---|
| `closure_scan.py` | 脚本：`opt`（B3LYP 优化 S0 和 T1）、`run`（扫描）、`analyse`（分析） |
| `closure_scan_colab.ipynb` | Colab GPU 笔记本，按顺序跑 5 个小分子和 4 个八环分子，最后出汇总表和图 |
| `*_S0.xyz` | 5 个已合成小分子的 UB3LYP/6-31G* S0 几何（取自 `analysis/dft_isomers.json`） |
| `PT08-*_xtbS0.xyz` | 4 个八环类的 GFN2-xTB 几何，作为 B3LYP 优化的起点；ρ 覆盖 0.026–0.160 |
| `biphenylene_scan.json` | 联苯撑试算结果（λ = 0–0.9，CPU） |

## 命令

```bash
python closure_scan.py run biphenylene_S0.xyz --name biphenylene --lam 0:1.4:0.1 --et1 2.0026
python closure_scan.py opt PT08-00001_xtbS0.xyz --name PT08-00001      # 先优化
python closure_scan.py run PT08-00001_S0.xyz --name PT08-00001 --et1 <opt 输出的 E_T1>
python closure_scan.py analyse biphenylene_scan.json
```

每算完一个点就写进 json，中断后重跑会从断点继续。
