# 进阶脚本速查 · `examples/`

桌面 GUI 覆盖 80% 的日常操作；这 4 个 CLI 脚本负责 GUI 之外的「满血」场景：论文级基准、消融实验、十万～百万级大库、4D 骨架跃迁筛选。所有脚本都需要按 [README 安装指南](../README.md#快速安装与使用) 装好 `torch` + `zao` 与模型权重，并在**仓库根目录**执行。

> 完整科研路线见 [实验实战指南](../docs/guides/EXPERIMENT_GUIDE.md)；防泄漏与能力边界见 [README § 能力边界](../README.md#能力边界与使用限制)。

---

## 1. 脚本总览

| 脚本 | 解决什么问题 | 主要输入 | 主要输出 |
| --- | --- | --- | --- |
| [`preflight_check.py`](preflight_check.py) | 实验前数据体检：化学域通过率、盐型/中和重复、标签冲突、骨架簇集中度 | `--input` 的 `.csv` / `.smi` / `.txt` | 终端报告 + 可选清洗后 CSV |
| [`stream_encode_library.py`](stream_encode_library.py) | 恒定内存流式编码 10k–1M+ SMILES（`ZAOTransformer.stream()` + `numpy.memmap`） | `.smi` / `.txt` / `.csv` + `--output-prefix` | `<prefix>.npy` + `<prefix>_index.csv` |
| [`rigorous_benchmark_ablation.py`](rigorous_benchmark_ablation.py) | 未见骨架 Holdout、Optuna 调参、ZAO vs 经典特征消融 | `--csv` + `--target-col` | 指标表、可选 `.joblib` 模型与预测 CSV |
| [`scaffold_hopping_screen.py`](scaffold_hopping_screen.py) | 在已编码大库中找「ZAO 4D 相似、ECFP4 2D 不相似」的骨架跃迁候选 | `--query` + `--library-npy` + `--library-index` | 排序命中列表 + 可选 CSV |

---

## 2. 教学数据集 `data/`

| 文件 | 内容 | 用途 |
| --- | --- | --- |
| [`esol_demo_24.csv`](data/esol_demo_24.csv) | 24 个分子的 ESOL 水溶性 `logS` | GUI Tab 2 一键载入；**仅 9 秒教学演示，不可用于泛化结论** |
| [`cns_bbb_demo_30.csv`](data/cns_bbb_demo_30.csv) | 30 个分子的 CNS / BBB 分类标签 | 分类建模与骨架划分演示 |
| [`demo_library.smi`](data/demo_library.smi) | SMILES 库 | 流式编码与虚拟筛选的迷你样例 |

---

## 3. 最小可运行示例

```bash
# Step 0 · 数据体检（先做这一步，避免盐型重复造成泄漏）
python examples/preflight_check.py \
  --input examples/data/esol_demo_24.csv \
  --smiles-col smiles --target-col logS \
  --scaffold generic --save-clean outputs/esol_clean.csv

# Step 1 · 大库流式编码（WSL2 全 GPU 环境用 --backend gpu）
python examples/stream_encode_library.py \
  --input examples/data/demo_library.smi \
  --output-prefix outputs/demo_lib \
  --backend auto --num-conformers 10 --batch-size 16

# Step 2 · 骨架跃迁筛选
python examples/scaffold_hopping_screen.py \
  --query "CC(=O)Oc1ccccc1C(=O)O" \
  --library-npy outputs/demo_lib.npy \
  --library-index outputs/demo_lib_index.csv \
  --top-k 20 --output-csv outputs/hops.csv

# Step 3 · 论文级基准 + 消融
python examples/rigorous_benchmark_ablation.py \
  --csv examples/data/esol_demo_24.csv \
  --smiles-col smiles --target-col logS \
  --task regression --n-trials 50 --cv 5 --ablation \
  --save-preds outputs/holdout_preds.csv
```

> Windows PowerShell 把行尾的 `\` 换成 `` ` ``；WSL2 全 GPU 流程请用 `~/zao-workspace/.venv/bin/python` 执行，并把路径换成 WSL 可见的挂载路径。

---

## 4. 关键参数速查

| 参数 | 出现于 | 建议值 | 说明 |
| --- | --- | --- | --- |
| `--num-conformers` | 编码 / 基准 | `10` | 每分子构象数，越大越慢、显存越高 |
| `--batch-size` | 全部 | `16`（8 GB 显存安全值） | 前向推理批大小；OOM 时降到 8 |
| `--chunk-size` | 编码 / 基准 | `200` | 构象生成的分块大小，控制峰值内存 |
| `--n-jobs` | 编码 / 基准 | `4`（16 GB RAM） | SMILES 标准化 / RDKit CPU 并行度 |
| `--backend` | 流式编码 | `auto` | `gpu` 需 WSL2 + `nvMolKit`；`cpu` 为通用回退 |
| `--n-trials` | 基准 / 消融 | 演示 `5–10`，正式 `50–100` | Optuna 试验次数，配合 `--timeout` 限时长 |
| `--cv` | 基准 | `5` | 内层骨架 CV 折数 |
| `--hop-min-zao` / `--hop-max-tanimoto` | 筛选 | `0.70` / `0.35` | 判定「骨架跃迁」的双阈值 |
| `--ablation` | 基准 | 正式实验开启 | 额外训练 `zao=False` 的经典特征基线 |

---

## 5. 结果解读的三条纪律

1. **先体检再建模**：盐型/中和形式重复会把同一分子拆进训练集与测试集，`preflight_check.py` 就是为了提前抓出这类泄漏。
2. **小数据不下结论**：`esol_demo_24.csv` 只有 24 个分子，19 训练 / 5 Holdout 时 `r2 < 0` 是正常现象；正式基准请用 ≥ 200–1000 化合物并报告 `rmse / mae / r2 / spearman_r`。
3. **消融要有对照**：报告 `ZAO + 经典特征` 与 `仅经典特征 (zao=False)` 的差值，才能说明 4D 表征本身的贡献；划分必须基于未见骨架，不能随机切分。

---

## 6. 相关文档

- [实验实战指南（中文）](../docs/guides/EXPERIMENT_GUIDE.md) · [English guide](../docs/guides/EXPERIMENT_GUIDE.en.md)
- [API 速查](../docs/API_REFERENCE.md) · [故障排查](../docs/TROUBLESHOOTING.md) · [开发者手册](../docs/DEVELOPMENT.md)
