# ZAO 分子工作台实验实战使用指南（从入门到论文级实验）

**简体中文** | [English](EXPERIMENT_GUIDE.en.md) | [返回项目主页](../../README.md)

本指南手把手带你在 **ZAO 分子工作台（Desktop GUI）**、**进阶 CLI 脚本（`examples/`）** 与 **Python API** 上完成分子表征分析、性质预测建模、骨架防泄漏审计、4D 骨架跃迁虚拟筛选以及论文级消融实验。所有示例均配套仓库内置的可运行数据集（`examples/data/`）与实测命令。

> **建议配合阅读**：若你想直观了解 ZAO 内部从 10 构象生成、双路 `3D EGNN + 2D GIN` 到 2,048 维表征的张量流向，可随时离线打开 [2D 全景架构图](../architecture/zao_architecture_2d.html) 或 [3D 立体架构图](../architecture/zao_architecture_3d.html)。

---

## 目录

1. [实验前必读：ZAO 的定位与实验路线图](#1-实验前必读zao-的定位与实验路线图)
2. [Step 0：数据准备与实验前体检（防泄漏与域过滤）](#2-step-0数据准备与实验前体检防泄漏与域过滤)
3. [实验 1（入门 · 桌面端）：4D 分子编码与化学空间探索](#3-实验-1入门--桌面端4d-分子编码与化学空间探索)
4. [实验 2（桌面端）：连续性质 QSAR 建模与新分子预测](#4-实验-2桌面端连续性质-qsar-建模与新分子预测)
5. [实验 3（科研规范 · 桌面端）：分子骨架划分与防泄漏检查](#5-实验-3科研规范--桌面端分子骨架划分与防泄漏检查)
6. [实验 4（论文级 · CLI）：未见骨架测试集评估与 ZAO 消融对比](#6-实验-4论文级--cli未见骨架测试集评估与-zao-消融对比)
7. [实验 5（药物发现 · CLI + GUI）：大库流式编码与 4D 骨架跃迁虚拟筛选](#7-实验-5药物发现--cli--gui大库流式编码与-4d-骨架跃迁虚拟筛选)
8. [实验 6（进阶 · Python API）：线性探针、自定义特征拼接与论文核查表](#8-实验-6进阶--python-api线性探针自定义特征拼接与论文核查表)
9. [参数速查表与常见问题排错（Troubleshooting）](#9-参数速查表与常见问题排错troubleshooting)

---

## 1. 实验前必读：ZAO 的定位与实验路线图

### 1.1 ZAO 擅长什么 vs 不适合什么

**SyntheticGestalt ZAO** 是一个 **冻结参数的纯小分子 4D 多构象基础模型**（2.23 亿参数，基于每个分子 10 个 3D 构象的玻尔兹曼能量加权聚合，输出 2,048 维表征）。

| 适用场景（ZAO 强项） | 不适用场景（请勿硬用） |
| :--- | :--- |
| **3D 构象敏感的 ADMET / 理化性质预测**（水溶性 logS、BBB 透脑性、渗透性、代谢稳定性） | **蛋白-配体复合物对接或亲和力姿态预测**（ZAO 不接受蛋白 3D 口袋输入） |
| **构象驱动的 4D 骨架跃迁虚拟筛选**（找出 2D 指纹不同但 3D 药效/形状相近的新骨架 Hit） | **从头分子生成或逆合成规划**（ZAO 是编码器，不是生成模型） |
| **小样本或中等规模（数百～数万）药物化学 QSAR 建模**（结合 SVM + LightGBM 融合） | **超小片段（`MW ≤ 100 Da`）或大分子/多肽/PROTAC（`MW ≥ 1,000 Da` 或含氢 `> 100` 原子）** |
| **多模态特征拼接**（将 2,048 维 4D 向量与蛋白/细胞表型向量拼接） | **含金属配合物或缺少 MMFF94 力场参数的特殊元素分子**（会返回 `NaN`） |

### 1.2 实验场景决策树

```mermaid
flowchart TD
    Start["准备开始 ZAO 实验"] --> Q0{"先做数据体检<br/>(examples/preflight_check.py)"}
    Q0 --> Q1{"你的核心实验目标是什么？"}
    Q1 -->|"探索几十~几千分子的 4D 相似性与 PCA 空间"| E1["实验 1：GUI「分子编码与分析」"]
    Q1 -->|"快速建模预测连续/分类性质 (QSAR)"| E2["实验 2：GUI「性质预测建模」"]
    Q1 -->|"检查数据集骨架分布与防泄漏划分"| E3["实验 3：GUI「骨架划分工具」"]
    Q1 -->|"发论文/严谨对比：Holdout 评估 + 消融 + 不平衡 ROC-AUC"| E4["实验 4：CLI「rigorous_benchmark_ablation.py」"]
    Q1 -->|"10万~100万大库编码 + 4D 骨架跃迁找新苗头"| E5["实验 5：CLI「stream_encode_library.py + scaffold_hopping_screen.py」"]
    Q1 -->|"线性探针 / 拼接蛋白与实验特征 / XGBoost & PyTorch"| E6["实验 6：Python API「ZAOTransformer + Pipeline」"]
```

### 1.3 双引擎与硬件配置选择

工作台支持一键切换 **Windows 原生引擎** 与 **WSL2 `nvMolKit` 全 GPU 引擎**：

| 硬件条件 | 推荐引擎与路线 | 安全默认参数 |
| :--- | :--- | :--- |
| **RTX 2080 8GB（Turing, CC 7.5）+ 16GB 内存** | 小批量（`< 500` 分子）用 **Windows 原生**（RDKit CPU 构象 + CUDA 推理）；千级以上切换 **WSL2 全 GPU** | `batch_size=16`, `chunk_size=200` (WSL2) / `500` (Win), `n_jobs=4`（强制 FP32） |
| **RTX 3090 / 4090 / A100 / H100（CC ≥ 8.0, 24GB+）** | **WSL2 / Linux 原生 `zao[gpu]`** | 自动开启原生 `bfloat16` 加速，可放宽至 `batch_size=128~256`, `chunk_size=2000~10000` |

> [!TIP]
> 在桌面工作台顶栏切换至 **WSL2 全 GPU** 时，系统会自动卸载 Windows 侧驻留的模型并清理 CUDA 显存，避免双进程抢占 8GB 显存。实验结束若暂时不用，可点击顶栏 **`释放显存`**。

---

## 2. Step 0：数据准备与实验前体检（防泄漏与域过滤）

在正式跑任何模型之前，先做数据体检能帮你避开 90% 的实验假象和报错。

### 2.1 输入文件格式规范

- **`.csv` 文件**：必须包含表头，至少有一列 SMILES（推荐命名为 `smiles`；若命名不同，工作台 GUI 可手动选择列，CLI 可用 `--smiles-col` 指定）。训练建模时需再有一列目标值（回归为连续浮点数，分类为 `0/1` 或类别字符串）。
- **`.smi` / `.txt` 文件**：每行一个分子，格式为 `SMILES` 或 `SMILES 分子名称`（空格/制表符分隔，空行与 `#` 开头注释行自动跳过）。**注意**：工作台文本框粘贴时，同时支持 `名称,SMILES`（逗号分隔）与 `SMILES 名称`（空格分隔）两种写法。

### 2.2 为什么必须检查盐型去重？（防泄漏关键）

ZAO 内部会调用 `standardize_smiles()` 提取最大母核片段并中和电荷。这意味着同一药物的不同盐型（例如 `阿司匹林钠盐` 与 `阿司匹林游离酸`）会被标准化成完全相同的母核 SMILES。如果它们同时出现在训练集和测试集，就会发生**隐蔽的数据泄漏**！

### 2.3 运行实验前体检脚本 `examples/preflight_check.py`

仓库内置了 3 个开箱即用的教学数据集：
- [`examples/data/esol_demo_24.csv`](../../examples/data/esol_demo_24.csv)：24 个经典药物的水溶性回归数据（`logS`）。
- [`examples/data/cns_bbb_demo_30.csv`](../../examples/data/cns_bbb_demo_30.csv)：30 个 FDA 药物的血脑屏障穿透分类数据（`bbb_class`：`1` 入脑 / `0` 外周）。
- [`examples/data/demo_library.smi`](../../examples/data/demo_library.smi)：52 个常见药物分子库（用于大库流式编码与 4D 虚拟筛选演示）。

在 PowerShell 中执行体检（可替换为你的数据集）：

```powershell
# 1. 检查水溶性回归数据集
.\.venv\Scripts\python.exe examples\preflight_check.py `
  --input examples\data\esol_demo_24.csv --smiles-col smiles --target-col logS

# 2. 检查自己的 CSV，并导出“去重 + 通过 ZAO 域过滤 + 带骨架列”的清洗版文件
.\.venv\Scripts\python.exe examples\preflight_check.py `
  --input your_dataset.csv --smiles-col smiles --name-col name --target-col y `
  --save-clean outputs\your_dataset_clean.csv
```

实测输出示例（`esol_demo_24.csv`）：

```text
=== ZAO Preflight Audit: esol_demo_24.csv ===
Total rows:           24
RDKit-valid SMILES:   24 (100.0%)
ZAO-eligible rows:    24 (100.0%)
Unique parent mols:   24 (colliding parent groups: 0)
Unique scaffolds:     generic=14 | murcko=17
Largest generic cluster: 6/24 (25.0%)
Recommended max CV folds (generic scaffold): 5
```

> [!NOTE]
> **静态预检 vs 实际 3D 构象生成**：`preflight_check.py` 能在 1 秒内检查分子量 `(100, 1000) Da`、含氢原子数 `≤ 100` 与静态 MMFF94 参数覆盖。但极少数分子（如特殊互变异构体或高度张力环）仍可能在真实 3D 构象嵌入或能量窗口 `[-300, 3000] kcal/mol` 阶段被 ZAO 跳过并返回 `NaN`，这是模型的正常物理保护机制。

---

## 3. 实验 1（入门 · 桌面端）：4D 分子编码与化学空间探索

**实验目的**：直观检验一组分子是否符合 ZAO 化学域，提取 2,048 维 4D 表征向量，并用 **余弦相似度热力图** 与 **2D PCA 化学空间投影** 观察分子间的 4D 空间聚类关系。

### 操作步骤

1. **启动工作台**：双击桌面 **`ZAO 分子工作台`** 快捷方式（或运行 `.\.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8765` 并打开浏览器）。
2. **载入分子集**：默认位于 **`分子编码与分析`** 标签页：
   - 新手可直接选择示例分子集（如 `经典小分子药物 (8 个)` 或 `激酶抑制剂 (6 个)`），点击 **`载入示例`**；
   - 或点击 **`导入 .csv / .smi 文件`**，选择仓库自带的 `examples/data/demo_library.smi`。
3. **实时结构校验预览**：下方的「分子结构实时校验预览」会自动渲染前 36 个分子的 RDKit 2D 结构，并标注分子量、含氢原子数与 `可编码` / 失败原因徽章。

![分子编码与结构预览](../screenshots/01-encode-preview.png)

4. **选择引擎与参数**：
   - 50 个以内分子直接用默认的 **`Windows 原生`** 即可；若超过几百个分子且已配置 WSL2，点击顶栏切换至 **`WSL2 全 GPU`**（`chunk_size` 会自动切换为安全值 `200`）。
   - 保持 `num_conformers=10`（官方默认 10 构象）、`batch_size=16`、`n_jobs=4`。
   - 填写「输出文件前缀」（例如 `kinase_demo`），点击 **`开始编码`**。
5. **解读结果与导出**：
   - **指标条**：查看 `有效分子`、`总耗时`、`峰值显存`（8GB 显卡通常约 3.7 GB）与 `构象后端`。
   - **余弦相似度热力图**：悬停任意格子可读取两分子的 4D 余弦相似度 `cos`（越接近 `1.0` 表示 4D 构象空间表征越相似）。
   - **2D PCA 化学空间投影**：观察第一/二主成分解释方差比，悬停散点查看分子名称与 L2 范数。
   - **下载数据**：点击 **`下载 .npy`**（推荐用于 Python 下游分析，保持 float32 精度）或 **`下载 .csv`**（含 `name`, `smiles`, `zao0 ~ zao2047`）。

![WSL2 GPU 编码结果与 PCA 可视化](../screenshots/02-encode-results.png)

---

## 4. 实验 2（桌面端）：连续性质 QSAR 建模与新分子预测

**实验目的**：用 `ZAORegressor` / `ZAOClassifier` 在图形界面中完成「特征提取 → 骨架交叉验证 → Optuna 融合调参（SVM + LightGBM）→ 保存模型 → 新分子预测」全流程。

### 操作步骤

1. 切换到左侧 **`性质预测建模`** 标签页。
2. **载入训练集**：
   - 新手点击左侧卡片右上角 **`载入 ESOL 水溶性示例 (24 分子)`**（即 `examples/data/esol_demo_24.csv`）；
   - 或点击 **`导入训练 CSV`** 上传你自己的数据集（如 `examples/data/cns_bbb_demo_30.csv`），在列映射栏分别指定 `SMILES 列` 和 `目标标签列 (y)` 后点击 **`确认列`**。
3. **理解并设置训练参数**：
   - **`模型保存名称`**：例如 `esol_solubility_model`（保存为 `models/<名称>.joblib`）。
   - **`任务类型`**：连续数值选 `回归 (ZAORegressor)`；离散标签选 `分类 (ZAOClassifier)`。
   - **`Optuna 调参次数 (n_trials)`**：默认 `10` 次适合快速跑通；正式实验建议 `30 ~ 100` 次。
   - **`骨架折数 (cv)`**：默认 `5` 折。**注意**：数据集独特骨架数必须 `≥ cv`，否则后端会提示降低 `cv`。
   - **`启用 ZAO 4D 表征`**：默认勾选。若取消勾选，可用于在 GUI 中快速跑一个纯经典描述符基线对比。
   - **`自动优选特征块 (search_blocks)`**：默认勾选。ZAO 内部 `default_features()` 包含 `zao`（始终保留）以及 `ecfp`、`fcfp`、`atom_pair`、`torsion`、`avalon`、`maccs`、`erg`、`rdkit` 共 9 个特征族（若勾选 Mordred 则是 10 个），Optuna 会为 `kernel (SVM)` 和 `trees (LightGBM)` 各自搜索最佳的特征块组合。
   - **`启用 Mordred 1,613 维描述符`**：默认关闭。Mordred 计算较慢且占用内存，建议仅在需要全量 2D 描述符做高阶实验时勾选。
4. 点击 **`开始训练模型`**，在日志框观察进度。

![性质预测建模与新分子预测](../screenshots/03-train-predict.png)

> [!IMPORTANT]
> **科学解读红线：看 CV 分数，不要只看 Parity Plot！**
> 训练完成后，左侧显示的 **CV 得分**（`kernel` / `trees` 在骨架交叉验证折上的得分）才代表模型对**未见骨架**的真实泛化能力；下方的 **Parity Plot** 展示的是模型在训练集上的拟合度（In-sample fit），在 `n=24` 这样的小样本上训练集 `R²` 往往很高，**绝不能直接将训练集拟合度当作论文中的泛化指标**。严谨的 Holdout 独立测试请见 [实验 4](#6-实验-4论文级--cli未见骨架测试集评估与-zao-消融对比)。

5. **预测新分子（右侧卡片）**：
   - 在 `选择本地模型` 下拉框中选中刚才训练好的模型（如 `esol_solubility_model`）。
   - 在文本框输入待预测分子的 SMILES（每行一个，支持 `名称,SMILES`），点击 **`开始预测`**。
   - 预测完成后，表格会显示逐分子预测值，点击 **`下载预测 CSV`** 即可导出结果。

---

## 5. 实验 3（科研规范 · 桌面端）：分子骨架划分与防泄漏检查

**实验目的**：在做任何 QSAR 对比实验前，先审计数据集的骨架集中度，并导出一份固定的骨架划分表，确保不同模型或消融实验使用完全一致的 Train/Test 划分。

### 操作步骤

1. 切换到左侧 **`骨架划分工具`** 标签页。
2. 点击 **`载入骨架对比示例 (12 分子)`**（或粘贴你自己的 SMILES 列表）。
3. 对比两种核心配置：
   - **`generic`（碳骨架，更严格）**：将所有杂原子剥离为碳、所有键级简化为单键。例如「吡啶环」和「苯环」都会被归为同一六元碳环骨架。适合防止高相似衍生系列泄漏。
   - **`murcko`（保留杂原子与键级）**：保留环系中的氮/氧/硫等杂原子与芳香键级，适合区分杂环差异较大的苗头库。
   - **`GroupKFold`** vs **`GroupShuffleSplit`**：分别用于生成 K 折交叉验证归属或一次性 Train/Test 划分。
4. 点击 **`执行划分`**，重点检查顶部指标与 Top 16 骨架结构图：
   - 如果 **`最大骨架簇占比 > 25%`**，说明数据集中某个先导系列过度集中，做骨架 K 折时各折样本数可能极度不均。
   - 点击 **`导出划分 CSV`**，即可将 `name, smiles, scaffold, split` 保存到 `outputs/`，用于锁定跨实验的划分方案。

![分子骨架划分工具](../screenshots/04-scaffold-split.png)

---

## 6. 实验 4（论文级 · CLI）：未见骨架测试集评估与 ZAO 消融对比

桌面工作台 v1 为保证界面简洁，未暴露时间预算 `timeout`、不平衡分类指标 `scoring`、特征磁盘缓存 `cache_dir` 以及独立未见骨架 Holdout 评估。仓库提供的 [`examples/rigorous_benchmark_ablation.py`](../../examples/rigorous_benchmark_ablation.py) 补齐了全部论文级实验能力。

### 6.1 实验 4A：连续性质回归与 `ZAO vs 经典描述符` 消融

以下命令在 `esol_demo_24.csv` 上划分 **20% 未见骨架 Holdout 测试集**，开启特征缓存 `.zao_cache`，并同时训练 `[ZAO + Classical]` 与 `[Classical Baseline (zao=False)]`：

```powershell
.\.venv\Scripts\python.exe examples\rigorous_benchmark_ablation.py `
  --csv examples\data\esol_demo_24.csv `
  --smiles-col smiles --target-col logS `
  --task regression --n-trials 5 --cv 5 `
  --ablation --cache-dir .zao_cache `
  --batch-size 16 --n-jobs 4
```

实测输出解读：
```text
Dataset: 24 total | train=19 | unseen-group holdout=5

[ZAO + Classical] (8.7s)
  Inner CV scores: {'kernel': -1.8233, 'trees': -3.4804}
  Selected blocks: {'kernel': ['zao', 'fcfp', 'atom_pair', 'avalon'], 'trees': ['zao', 'atom_pair', 'maccs', 'erg', 'rdkit']}
  Holdout metrics: {'n_test': 5, 'r2': -0.5555, 'rmse': 1.509, 'mae': 1.2635, 'spearman_r': -0.7}

[Classical Baseline (zao=False)] (0.5s)
  Inner CV scores: {'kernel': -1.5907, 'trees': -3.4804}
  Selected blocks: {'kernel': ['ecfp', 'fcfp', 'avalon', 'maccs', 'rdkit'], 'trees': ['ecfp', 'torsion', 'erg', 'rdkit']}
  Holdout metrics: {'n_test': 5, 'r2': -0.4163, 'rmse': 1.44, 'mae': 1.216, 'spearman_r': -0.3}
```

> [!TIP]
> **从这个真实输出你能学到什么？**
> 1. `esol_demo_24.csv` 仅 24 个分子（训练集 19 个、Holdout 5 个），主要用于 **10 秒内快速走通脚本与验证环境**；在如此小的样本量下，2,048 维的 ZAO 向量在未见骨架上极易出现 `r2 < 0`。
> 2. 真实科研中，建议在 **≥ 200～1,000+ 个分子** 的数据集上将 `--n-trials` 提高到 `50 ~ 100`、配合 `--timeout 600`（单学习器限时 10 分钟），并同时汇报 **Inner CV** 与 **Holdout** 上的 `rmse`、`mae`、`r2` 和 `spearman_r`（排序相关性）。

### 6.2 实验 4B：分类任务与不平衡活性筛选（`roc_auc` / `average_precision`）

在真实高通量筛选（HTS）或活性预测中，阳性率常只有 1%～5%。若使用默认的 `accuracy`，模型只要全猜阴性就能拿到 95%+ 的准确率。**务必显式指定 `--scoring roc_auc` 或 `--scoring average_precision`**！

`rigorous_benchmark_ablation.py` 对分类任务已内置 **`StratifiedGroupKFold`**，在保证骨架严格不跨组的同时维持 Holdout 测试集的阴阳样本比例，并自动输出 `roc_auc`、`pr_auc` 与阳性概率 `prob_pos`：

```powershell
.\.venv\Scripts\python.exe examples\rigorous_benchmark_ablation.py `
  --csv examples\data\cns_bbb_demo_30.csv `
  --smiles-col smiles --target-col bbb_class `
  --task classification --scoring roc_auc `
  --n-trials 5 --cv 5 --ablation --cache-dir .zao_cache `
  --batch-size 16 --n-jobs 4 `
  --save-model models\bbb_ablation.joblib `
  --save-preds outputs\bbb_holdout_preds.csv
```

*(注：`cns_bbb_demo_30.csv` 同样为 30 分子教学演示集，实测约 15 秒完成；在 `--save-preds` 导出的 CSV 中，可按 `prob_pos` 降序排列，直接计算真实项目所需的 **富集因子 EF@1% / EF@5%**。)*

### 6.3 实验 4C：按时间批次或 Assay 划分（`--group-col`）

如果项目中有合成日期批次或不同实验室测定的 Assay 来源列（例如 `assay_batch`），只需追加 `--group-col assay_batch`，脚本便会严格按该分组划分训练集与测试集，模拟真实药物化学研发的“用历史项目预测未来新化合物”场景。

### 6.4 实验 4D：GPU 消融实验的严谨可复现规范

- **非比特级可复现**：由于 `nvMolKit` 在 GPU 上生成 3D 构象存在微小随机性，同一分子两次实时编码得到的 2,048 维向量会有细微浮点差异。
- **最佳实践**：运行消融或对比多个下游超参时，务必传入 `--cache-dir .zao_cache`（磁盘缓存一次计算的特征矩阵）和 `--random-state 42`，这样 `[ZAO + Classical]` 与多组调参将共享完全一致的输入特征，对比绝对公平。

---

## 7. 实验 5（药物发现 · CLI + GUI）：大库流式编码与 4D 骨架跃迁虚拟筛选

**实验目的**：演示如何以**恒定内存**编码大规模化合物库，并以已知活性苗头化合物（Hit）为探针，检索 **4D 构象空间相似但 2D 拓扑骨架全新** 的骨架跃迁（Scaffold Hopping）候选分子。

### 7.1 第一步：流式编码分子库（`examples/stream_encode_library.py`）

脚本通过 `ZAOTransformer.stream()` 配合 `numpy.memmap` 逐块写入磁盘，无论库有 52 个还是 100 万个分子，主机内存始终受 `--chunk-size` 约束：

```powershell
# Windows 原生运行（CPU 构象 + GPU 推理，适合百～千级库快速测试）
.\.venv\Scripts\python.exe examples\stream_encode_library.py `
  --input examples\data\demo_library.smi `
  --output-prefix outputs\demo_lib_zao `
  --backend cpu --batch-size 16 --chunk-size 200 --n-jobs 4
```

如果是 **十万～百万级超大分子库**，强烈建议切换到 **WSL2 全 GPU 环境**（开启 `nvMolKit` GPU 构象加速）：

```bash
# 在 WSL2 Ubuntu 中运行
~/zao-workspace/.venv/bin/python examples/stream_encode_library.py \
  --input /mnt/c/path/to/your_large_library.smi \
  --output-prefix /mnt/c/path/to/library_zao \
  --backend gpu --batch-size 16 --chunk-size 200 --n-jobs 4
```

*(ZAO 还自带官方命令行工具，适合快速导出单文件：`.\.venv\Scripts\zao.exe encode examples\data\demo_library.smi -o outputs\lib.npy --conformer-backend cpu --batch-size 16 --chunk-size 200 --jobs 4`。)*

在 `demo_library.smi` 上的实测输出为：`Done in 8.66s | valid=52/52 | failed=0 | peak_vram=3735.1 MiB`，生成 `outputs/demo_lib_zao.npy`（形状 `(52, 2048)`）和索引文件 `outputs/demo_lib_zao_index.csv`。

### 7.2 第二步：执行 4D 骨架跃迁检索（`examples/scaffold_hopping_screen.py`）

以 EGFR 激酶抑制剂 **Gefitinib**（`COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1`）为 Query，在刚编码好的 52 分子库中检索：

```powershell
.\.venv\Scripts\python.exe examples\scaffold_hopping_screen.py `
  --query "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1" `
  --library-npy outputs\demo_lib_zao.npy `
  --library-index outputs\demo_lib_zao_index.csv `
  --top-k 10 --output-csv outputs\demo_gefitinib_screen.csv
```

实测前 4 名结果非常具有启发性：

```text
Rank  Name                 ZAO_4D  ECFP4_2D   Hop  SMILES
   1  Sildenafil           0.7333    0.1635   YES  ...
   2  Lapatinib            0.7310    0.3168   YES  ...
   3  Pravastatin          0.6822    0.0631     -  ...
   4  Erlotinib            0.6575    0.4079     -  ...
```

- **多 Query 融合检索**：如果你手头有多个已知活性分子，可以一次传入多个 `--query "SMI1" "SMI2"`，并用 `--fuse max`（只要求像其中任一活性分子）或 `--fuse mean`（要求与多分子中心都相似）合并打分。

### 7.3 4D ZAO × 2D ECFP4 四象限判读法

| 象限 | ZAO 4D 余弦 | ECFP4 2D Tanimoto | 药物化学含义与后续决策 |
| :--- | :--- | :--- | :--- |
| **Ⅰ. 经典 R 基衍生物** | 高 | 高（`> 0.35`） | 如 `Erlotinib`（`0.6575 / 0.4079`），同为喹唑啉母核，属于同系列优化（SAR 扩增） |
| **Ⅱ. 真正的 4D 骨架跃迁 (`Hop=YES`)** | **高（`≥ 0.70`）** | **低（`≤ 0.35`）** | 如 `Lapatinib`（`0.7310 / 0.3168`），2D 拓扑差异大但 4D 药效特征高度一致，**优先作为专利突破/骨架跃迁候选** |
| **Ⅲ. 2D 像但 3D 构象悬崖** | 低（`< 0.60`） | 高 | 二维看似相似，但取代基导致优势构象发生剧烈折叠或电性翻转，需警惕活性悬崖 |
| **Ⅳ. 无关背景分子** | 低 | 低 | 淘汰 |

### 7.4 第三步：回流到桌面工作台做结构复核

将 `outputs/demo_gefitinib_screen.csv` 中的 Top 候选与 Query 分子一起导入桌面工作台 **Tab 1（分子编码与分析）**，即可直观对比它们的 2D 化学结构、在 2D PCA 空间中的相对聚集位置以及彼此之间的余弦热力图。

---

## 8. 实验 6（进阶 · Python API）：线性探针、自定义特征拼接与论文核查表

### 8.1 片段 A：零泄漏的纯 ZAO 4D 线性探针（Linear Probe）

当你想在论文中单独评估 **ZAO 纯 4D 表征（不混杂 ECFP/RDKit 等手工特征）** 的线性可分性时，务必将 `StandardScaler` 放进 `Pipeline` 并在 `GroupKFold` 折内拟合，严禁全库标准化后再划分：

```python
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from zao import ZAOTransformer, scaffold_groups

# 1. 仅编码一次并过滤极少数 NaN 行
tf = ZAOTransformer(device="cuda", conformer_backend="cpu", batch_size=16, n_jobs=4)
X_all = tf.transform(smiles_list)
valid = ~np.isnan(X_all[:, 0])

X = X_all[valid]
y = np.asarray(targets, dtype=float)[valid]
groups = scaffold_groups([s for s, ok in zip(smiles_list, valid) if ok], scaffold="generic")

# 2. 折内标准化 + Ridge 线性探针
pipe = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
cv = GroupKFold(n_splits=5)
scores = cross_validate(
    pipe, X, y, groups=groups, cv=cv,
    scoring=("r2", "neg_root_mean_squared_error"),
)
print("5-fold Scaffold CV R2:  ", scores["test_r2"].mean(), "±", scores["test_r2"].std())
print("5-fold Scaffold CV RMSE:", (-scores["test_neg_root_mean_squared_error"]).mean())
```

### 8.2 片段 B：自定义 `FeatureUnion` 拼接外部多模态特征

`ZAORegressor` / `ZAOClassifier` 支持接收任意遵循 sklearn `FeatureUnion` 接口的特征组合器：

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import FeatureUnion
from zao import ZAORegressor, ZAOTransformer, MorganTransformer, RDKitDescriptorTransformer

class ExternalFeatureLookup(BaseEstimator, TransformerMixin):
    """示例：按 SMILES 映射预先计算好的蛋白口袋/细胞表型特征矩阵。"""
    def __init__(self, lookup_dict):
        self.lookup_dict = lookup_dict
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        import numpy as np
        return np.vstack([self.lookup_dict[s] for s in X]).astype(np.float32)
    def get_feature_names_out(self, input_features=None):
        dim = len(next(iter(self.lookup_dict.values())))
        return [f"ext_{i}" for i in range(dim)]

features = FeatureUnion([
    ("zao", ZAOTransformer(device="cuda", batch_size=16, n_jobs=4)),
    ("ecfp", MorganTransformer(n_jobs=4)),
    ("rdkit", RDKitDescriptorTransformer(n_jobs=4)),
    ("protein_assay", ExternalFeatureLookup(my_assay_dict)),
])
model = ZAORegressor(features=features, n_trials=50, cv=5, cache_dir=".zao_cache")
model.fit(train_smiles, train_y)
```

### 8.3 片段 C：直接将 `.npy` 喂给 XGBoost / PyTorch

利用实验 5 导出的 `outputs/demo_lib_zao.npy`，可直接用 `np.load("outputs/demo_lib_zao.npy")` 加载 `(N, 2048)` 的 `float32` 矩阵，配合 `~np.isnan(X[:, 0])` 过滤无效行后送入 XGBoost、CatBoost 或自定义 PyTorch MLP / 多任务网络。

### 8.4 论文级实验报告核查表（Paper Checklist）

- [ ] **去重与标准化**：已用 `preflight_check.py` 检查并去除了同一母核的不同盐型/电荷态重复分子。
- [ ] **骨架防泄漏划分**：已使用 `scaffold_groups(..., scaffold="generic")` 或时间/批次 `--group-col` 划分未见骨架 Holdout 测试集。
- [ ] **域覆盖率披露**：明确报告数据集通过 ZAO 化学域校验的比例（`valid / total`）与被过滤分子的处理方式。
- [ ] **指标匹配任务**：回归同时报告 `RMSE`、`MAE`、`R²`、`Spearman r`；不平衡分类报告 `ROC-AUC`、`PR-AUC` 与 `EF@1%/5%`，不使用 `accuracy` 误导结论。
- [ ] **消融与统计检验**：给出固定随机种子 / 多折交叉验证的均值 ± 标准差，并与 `zao=False` 纯经典基线做配对对比。
- [ ] **协议合规声明**：论文或内部报告中注明 `syntheticgestalt/zao` 遵守 **SG-TVAR-1.0** 协议（仅限科研与内部评估，未再分发权重）。

---

## 9. 参数速查表与常见问题排错（Troubleshooting）

### 9.1 核心参数速查表

| 参数名 | GUI 位置 | CLI 对应参数 | 默认值 | 调优与安全建议 |
| :--- | :--- | :--- | :--- | :--- |
| `num_conformers` | Tab 1 | `--num-conformers` | `10` | 官方预训练标准为 `10`；增大至 `20~50` 会线性增加耗时与显存，通常保持 `10` 即可 |
| `batch_size` | Tab 1 / 2 | `--batch-size` | `16` | **8GB 显卡安全上限建议 `16`**；24GB+ 显存（CC ≥ 8.0）可调至 `128~256` |
| `chunk_size` | Tab 1 | `--chunk-size` | `200` / `500` | WSL2 GPU 构象建议 `200`；Windows CPU 构象建议 `500`；控制内存与显存峰值 |
| `n_jobs` | Tab 1 / 2 | `--n-jobs` | `4` | **16GB 主机内存建议 `4`**；过高会导致多进程复制 RDKit/Mordred 内存溢出 |
| `n_trials` | Tab 2 | `--n-trials` | `10` / `50` | 快速联调用 `5~10`；正式论文/项目调参建议 `50~100`（配合 `--timeout`） |
| `cv` | Tab 2 / 3 | `--cv` | `5` | 必须 `≤` 训练集独特骨架数 |
| `scoring` | *(仅 CLI)* | `--scoring` | `None` | 不平衡分类必设 `roc_auc` 或 `average_precision` |
| `cache_dir` | *(仅 CLI)* | `--cache-dir` | `None` | 消融/重复调参必设（如 `.zao_cache`），避免重复生成构象与特征 |

### 9.2 常见故障排查（10 条高频问题）

1. **CUDA Out of Memory (显存溢出)**
   - 确认 `batch_size=16`、`chunk_size=200`；若仍报错，点击顶栏 **`释放显存`**，或关闭占用显存的浏览器硬件加速/其他程序；切勿在 Windows 刚跑完后未释放显存就手动另起 WSL2 脚本。
2. **部分分子输出 `NaN`**
   - 正常现象：不满足 `100 < MW < 1,000 Da`、含氢原子数 `> 100`、缺少 MMFF94 参数或 3D 构象能量不在 `[-300, 3000] kcal/mol` 的分子会被跳过。先运行 `examples/preflight_check.py` 排查原因。
3. **报错：`数据集仅包含 X 种独特分子骨架，不足以做 Y 折骨架划分`**
   - 降低 `cv` 至 `≤ X`，或先用 `preflight_check.py` 检查数据集是否几乎全由同一个母核衍生而来。
4. **顶栏 `WSL2 全 GPU` 按钮呈灰色禁用状态**
   - 检查 WSL2 Ubuntu 中是否已按主 README 安装 `~/zao-workspace/.venv` 与 `zao[gpu]`，然后在 **`环境与文件管理`** 页点击 **`刷新全部状态`** 查看具体报错。
5. **Hugging Face 权重下载报 401 / 403 权限错误**
   - 需先在浏览器访问 [`syntheticgestalt/zao`](https://huggingface.co/syntheticgestalt/zao) 页面同意 `SG-TVAR-1.0` 协议，再在终端执行 `hf auth login`。
6. **勾选 Mordred 后内存飙升或极慢**
   - Mordred 含 1,613 维 2D 描述符，在 16GB 内存机器上高并发极易吃满内存。务必保持 `n_jobs ≤ 4`，非必要时关闭 Mordred（大多数任务 `ZAO + 8 组 RDKit 指纹` 已足够强）。
7. **不平衡数据集训练完准确率很高但毫无筛选价值**
   - 改用 CLI [`examples/rigorous_benchmark_ablation.py`](../../examples/rigorous_benchmark_ablation.py) 并传入 `--scoring roc_auc` 或 `--scoring average_precision`，同时导出 `prob_pos` 概率排序。
8. **两次编码同一批分子得到的结果有小数点后第 4~5 位差异**
   - `nvMolKit` GPU 构象生成非比特级确定性。严格对比实验时请编码一次保存 `.npy` 或启用 `--cache-dir`。
9. **GUI 里的 Parity Plot R² 很高，但预测新分子误差很大**
   - Parity Plot 显示的是训练集内拟合度，不是泛化指标。请查看同一页面的 **CV 得分**，并用 `rigorous_benchmark_ablation.py` 跑独立未见骨架 Holdout 验证。
10. **Windows 训练的模型想在 WSL2 预测（或反之）**
    - 工作台已通过 `.meta.json` 自动记录训练引擎并在预测时自动路由；注意确保两端 `zao` / `scikit-learn` / `lightgbm` 版本兼容。
