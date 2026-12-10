# ZAO 分子工作台 (ZAO Molecular Workbench)

**简体中文** | [English](README.en.md)

[![CI](https://github.com/FelixJiashengFu/zao-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/FelixJiashengFu/zao-workbench/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/FelixJiashengFu/zao-workbench?display_name=tag&sort=semver)](https://github.com/FelixJiashengFu/zao-workbench/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Platforms](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20WSL2-lightgrey.svg)

📖 **新手与科研必读**：[ZAO 实验实战使用指南（从桌面入门到论文级消融实验）](docs/guides/EXPERIMENT_GUIDE.md)

**v0.6.0 已发布**。新增异步任务取消、进度与刷新重连、跨面板操作、历史复现和智能推荐。图表交互、表格分页、后台轮询和键盘导航也有改进。见[更新日志](CHANGELOG.md)。

🌐 **v0.5.0 已发布**：顶栏新增离线中英双语切换（`中 / EN`，覆盖全部 9 个功能面板与 17 节「原理与公式」，支持 `?lang=zh|en`），并修复 macOS ExFAT 外接盘 `._*` 元数据与自定义 `HF_HUB_CACHE` / `HF_HOME` 探测 → [更新日志](CHANGELOG.md)

🔭 **v0.4.0 已发布**：相似性检索 / 虚拟筛选、化学空间聚类与 MaxMin 多样性挑选、可见的任务队列与持久化历史，以及与 [页间 PDF](https://github.com/FelixJiashengFu/Yejian-PDF) 同款的深色玻璃界面 → [截图与说明](#v04-检索聚类队列与页间同款玻璃界面)

📐 **原理与公式（v0.3 新增）**：应用内新增「原理与公式」页，用 17 节讲清从 SMILES 到 2,048 维向量、骨架划分、下游建模到 EGMOF 扩散采样的数学，公式离线渲染并标注来源可信度 → [应用内预览与目录](#应用内原理与公式页v03-新增) · [Markdown 版 THEORY.md](docs/THEORY.md)

为 **SyntheticGestalt ZAO**（4D 多构象小分子基础模型）打造的本地桌面图形化工作台，提供无黑框独立应用窗口体验，支持 **Windows**（原生引擎 / WSL2 `nvMolKit` 全 GPU 引擎一键切换）与 **macOS**（CPU，Apple Silicon 自动启用 MPS 加速）。

---

## 核心特性

1. **双引擎调度与显存保护**
   - **Windows 原生引擎**：RDKit CPU 多线程构象生成 + NVIDIA CUDA 神经网络推理。
   - **WSL2 全 GPU 引擎**：通过 WSL2 Ubuntu 调用 `nvMolKit` 在 GPU 上并行生成 3D 构象并直接推理。
   - **自动显存互斥**：切换至 WSL2 引擎时自动卸载 Windows 侧驻留的模型缓存并清理 CUDA 显存；顶栏提供实时 RTX 显存/温度、系统可用内存监控，以及 **`释放显存`** / **`关闭服务`** 按钮。

2. **九大功能模块**
   - **分子编码与分析**：支持预设示例、导入 `.csv`/`.smi` 或粘贴 SMILES；实时渲染 RDKit 2D 结构并校验分子量 (`100 ~ 1000 Da`)、含氢原子数 (`≤ 100`) 与 MMFF94 力场参数；编码后输出 2,048 维 `.npy` / `.csv`，并绘制交互式 **余弦相似度热力图** 与 **2D PCA 化学空间投影**。
   - **相似性检索与虚拟筛选（v0.4 新增）**：每次编码输出（`outputs/*.npy` + 同名 `.csv`）以及 [`stream_encode_library.py`](examples/stream_encode_library.py) 流式编码的大库（`<prefix>.npy` + `<prefix>_index.csv`）都会自动成为可检索的表征库；用库内分子或一个全新 SMILES 作查询，按余弦相似度返回 Top-K 近邻，附 2D 结构、相似度条与 CSV 导出。
   - **化学空间聚类与多样性挑选（v0.4 新增）**：在 L2 归一化后的表征上做 k-means++ 聚类（多次重启取惯性最小），给出每簇代表分子、簇内平均余弦与余弦轮廓系数；再用 MaxMin 贪心挑出两两最远的代表子集，导出带簇标签的 CSV。
   - **性质预测建模 (`ZAORegressor` / `ZAOClassifier`)**：支持导入 CSV 或一键载入内置 **24 分子 ESOL 水溶性示例**，基于骨架交叉验证与 Optuna 自动调参训练融合模型（SVM + LightGBM），并支持加载 `models/` 中已保存的模型预测新分子。
   - **骨架划分工具 (`scaffold_groups`)**：支持 `generic`（碳骨架）与 `murcko`（保留杂原子与键级）对比，执行 `GroupKFold` 或 `GroupShuffleSplit`，展示 Top 骨架 2D 结构与最大簇占比并导出 CSV。
   - **MOF 逆向生成与配体联用 (`EGMOF` / `egmof-rs`)**：通过子进程调度零 Python 依赖的独立 Rust ONNX 引擎 `egmof-rs` 条件生成高吸附 MOF（自动释放 ZAO GPU 显存），拆解并封端其中的已知（248 个目录）与全新 SELFIES 有机配体，一键送入 ZAO 做 4D 探索、溶解度筛选与骨架去重（并可选在隔离 Python 环境中组装 `.cif` 晶体）；按母体 MOF 金属节点的连接方式标注 `-COOH` 封端置信度，详见 [EGMOF 联合集成指南](docs/guides/EGMOF_INTEGRATION.md)。
   - **原理与公式（v0.3 新增）**：17 节可搜索的原理页——构象与 MMFF94、EGNN / GIN、玻尔兹曼系综、PCA 与骨架划分、SVM + LightGBM、EGMOF 的 DDPM / DDIM 与 WMSE、`[Lr]` 封端……每个公式带「与代码一致 / 标准形式 / 依架构图整理」徽章，内含可拖动温度的玻尔兹曼权重交互演示，支持 `#theory` / `#th-<章节>` 深链接。
   - **任务队列与历史（v0.4 新增）**：占用模型的任务（编码 / 训练 / 预测 / EGMOF）按提交顺序先进先出执行，顶栏胶囊与底部进度线实时显示运行中与排队任务；每次运行结束写入 `jobs/history/`，重启后仍可按类型、状态筛选，查看参数与输出文件并直接下载。
   - **环境与文件管理**：集中查看双引擎状态、EGMOF 引擎状态、本地模型列表与 `outputs/` 输出文件。

3. **页间同款玻璃界面（v0.4 改版）、亮 / 暗色主题与中英双语（v0.5 新增）**
   - 夜间是深海军蓝星空、日间是浅蓝灰纸面，顶栏与侧栏为悬浮的毛玻璃胶囊，珊瑚色为唯一强调色；分子结构放在暖色「纸面」卡片上，夜间也清晰可读。
   - 顶栏主题开关默认跟随系统，选择保存在浏览器本地；`?theme=dark` / `?theme=light` 可临时覆盖。热力图与散点图的配色随主题切换。
   - **离线中英双语切换（`中 / EN`）**：顶栏胶囊可零刷新即时切换全站 9 个功能面板、图表、任务历史与 17 节「原理与公式」内容；偏好保存至 `localStorage`（键 `zao-lang`），并支持 `?lang=zh` / `?lang=en` 临时覆盖，完全离线不依赖外链资源。
   - 遵循 `prefers-reduced-motion`；不支持 `backdrop-filter` 的浏览器自动退回不透明面板；带打印样式。

---

## 使用实例截图

### 1. 分子结构实时校验与预览
支持导入 `.csv` / `.smi` 或载入预设分子集，自动渲染 RDKit 2D 结构并校验分子量（100~1000 Da）、含氢原子数（≤ 100）与 MMFF94 力场参数：

![分子编码与结构预览](docs/screenshots/01-encode-preview.png)

### 2. WSL2 `nvMolKit` 全 GPU 编码与空间可视化
一键切换至 WSL2 全 GPU 引擎生成 2,048 维表征，实时统计耗时与峰值显存，并绘制交互式余弦相似度热力图与 2D PCA 化学空间投影：

![WSL2 GPU 编码结果与 PCA 可视化](docs/screenshots/02-encode-results.png)

### 3. 性质预测建模与新分子预测 (`ZAORegressor`)
基于 24 分子 ESOL 水溶性数据集进行骨架交叉验证与 Optuna 自动调参（融合 SVM + LightGBM），输出 Parity Plot 拟合图与新分子预测结果：

![性质预测建模与新分子预测](docs/screenshots/03-train-predict.png)

### 4. 分子骨架划分与防泄漏检查 (`scaffold_groups`)
支持 `generic` 与 `murcko` 骨架定义及 `GroupKFold` / `GroupShuffleSplit` 划分，直观展示高频分子骨架 2D 结构与最大簇占比：

![分子骨架划分工具](docs/screenshots/04-scaffold-split.png)

---

## v0.4 检索、聚类、队列与页间同款玻璃界面

> 截图由测试替身编码器生成（以 2,048 位 Morgan 指纹代替 ZAO 向量，用于在无 GPU 权重的环境里截图），界面与流程是真实的，相似度数值只作示意；接入真实 ZAO 权重后数值会不同。

### 相似性检索与虚拟筛选

选择一个表征库，以库内分子（如 Aspirin）或一个新 SMILES 作查询，返回按余弦相似度排序的近邻：

![相似性检索：查询分子与 Top-K 命中](docs/screenshots/10-similarity-search.png)

> 用真实 ZAO 权重流式编码的 52 分子库 `demo_lib_zao` 实测：Caffeine 的最近邻是只差一个甲基的 Theophylline（余弦 0.878），其余分子都在 0.3 左右。

### 化学空间聚类与 MaxMin 多样性挑选

PCA 投影按簇着色（前 8 簇使用经色盲安全校验的分类色，更多的簇合并为「其他」），点击图例可聚焦单簇；右侧列出每簇规模与代表分子，下方是 MaxMin 挑出的多样性子集：

![k-means 聚类、簇概览与 MaxMin 挑选](docs/screenshots/11-cluster-maxmin.png)

### 任务队列与历史

一个编码任务正在运行、另一个排在其后时：顶栏胶囊显示当前任务与等待数，侧栏徽标计数，底部是 页间 式的进度线；历史记录可展开查看参数与输出文件：

![任务队列与历史记录](docs/screenshots/12-queue-history.png)

当前开发版支持取消异步任务、查看结构化进度，并在刷新页面后重新连接任务。编码、检索、聚类和训练结果可带入下游面板。有复现参数的历史记录可载入面板或重新运行。编码、训练和聚类面板的智能推荐卡会提示可用参数，训练 CSV 预检会给出骨架与评分建议。

### 日间与夜间

| 日间 · 纸面玻璃 | 夜间 · 星空玻璃 |
| --- | --- |
| ![日间主题](docs/screenshots/13-glass-light.png) | ![夜间主题下的编码结果](docs/screenshots/14-glass-dark-encode.png) |

---

## 应用内「原理与公式」页（v0.3 新增）

工作台的第六个标签页把每一步背后的数学讲清楚：50 余个公式块覆盖构象生成、EGNN / GIN、玻尔兹曼系综聚合，到 PCA、骨架划分、SVM + LightGBM、EGMOF 扩散采样与 `[Lr]` 封端的全部环节。**公式用浏览器原生 MathML 离线渲染**（无 CDN、无构建步骤），支持关键词搜索、目录滚动跟随和 `#theory` / `#th-<章节>` 深链接；同一份内容的 Markdown / LaTeX 版见 [`docs/THEORY.md`](docs/THEORY.md)。

![原理与公式页总览：读图说明、章节目录与第 0 节](docs/screenshots/07-theory-overview.png)

### 一图看懂流水线

```mermaid
flowchart TB
    subgraph S0["STAGE 0 · 物理构象生成（非 AI）"]
        direction LR
        A["SMILES"] --> B["化学域过滤<br/>MW 100–1000 · ≤100 原子"] --> C["ETKDGv3 + MMFF94<br/>K = 10 个构象"]
    end
    subgraph S1["STAGE 1 · 单构象双路编码"]
        direction LR
        D["3D EGNN ⊕ 2D GIN"] --> E["64-Query 池化<br/>RBF 距离偏置 Transformer"]
    end
    subgraph S2["STAGE 2 · 构象系综聚合"]
        direction LR
        F["玻尔兹曼加权<br/>T = 1.0"] --> G["6 层 Transformer<br/>d = 2048"]
    end
    S0 --> S1 --> S2 --> H(["2,048 维 4D 向量"])
    H --> I["SVM + LightGBM<br/>性质预测"]
    H --> J["PCA · 骨架跃迁<br/>虚拟筛选"]
    H --> K["EGMOF 配体<br/>ZAO 筛选"]
```

### 每个公式都标明来源可信度

科研文档最怕「看起来像源码」的示意式，所以每个公式块右上角都有徽章，区分三种来源：

| 徽章 | 含义 |
| --- | --- |
| 🟢 **与代码一致** | 与本仓库源码逐项对应，可在每节「源码定位」中核对（测试会校验被引用的函数确实存在） |
| 🔵 **标准形式** | 教科书 / 原论文的标准写法，ZAO 或第三方库按此思路实现；具体参数化以其源码为准 |
| 🟠 **依架构图整理** | 依据官方 2D 架构图与文档整理的示意，**不是** `zao` 源码的逐行转写 |

### 17 节内容一览

| § | 章节 | 主要公式 |
| --- | --- | --- |
| 0 | 从 SMILES 到 2,048 维 4D 表征：四级流水线 | 整体映射、2.23 亿参数分布、FP32 权重体积 |
| 1 | 化学域硬约束与分子标准化 | 可编码判据 |
| 2 | 构象生成与 MMFF94 力场能量 | MMFF94 各能量项、键伸缩（含三次 / 四次修正）、带缓冲静电项、重原子 RMSD |
| 3 | 3D 几何分支：EGNN | 边消息、坐标更新（等变）、节点更新（不变）、等变性约束 |
| 4 | 2D 拓扑分支：GIN | GIN 聚合（Xu et al., 2019） |
| 5 | 64-Query 子结构交叉注意力与几何质心 | 交叉注意力池化、质心距离矩阵 |
| 6 | RBF 距离偏置注意力与单构象向量 | 16 中心高斯 RBF 展开、距离偏置注意力 |
| 7 | 玻尔兹曼能量加权与 6 层系综 Transformer | 能量加权 softmax、Post-Norm、GELU、逐层参数量核算（6 × 33,576,960 = 201,461,760）、**交互演示** |
| 8 | 表征几何：L2 范数、余弦相似度与 PCA | 范数、余弦热力图、PCA 与解释方差比 |
| 9 | Bemis–Murcko 骨架划分与数据泄漏控制 | 骨架定义、分组约束、最大簇占比 |
| 10 | 下游建模：SVM + LightGBM 软投票与 Optuna | ε-SVR、RBF 核、二阶目标与分裂增益、软投票、TPE |
| 11 | 评价指标定义 | R² / RMSE / MAE、准确率与加权 F1、ROC-AUC（CLI） |
| 12 | 4D 骨架跃迁虚拟筛选判据 | Tanimoto、cos ≥ 0.70 ∧ Tanimoto ≤ 0.35、大库内存估算 |
| 13 | EGMOF 条件扩散逆向生成与 WMSE 筛选 | DDPM 前向与闭式解、DDIM 采样、WMSE |
| 14 | `[Lr]` 连接位点封端化学与置信度判定 | 封端规则、PORMAKE 连接点几何、置信度 |
| 15 | 显存、精度与批大小的工程权衡 | 权重显存 P × b、BF16 / FP32 选择 |
| 16 | 术语表与参考文献 | 术语速查、12 条参考文献 |

### 交互演示：玻尔兹曼权重

第 7 节内置一个可拖动的温度滑块：实时看到 10 个构象的权重与有效构象数 `N_eff = exp(H)` 如何随 T 变化（演示用能量为虚构数值；`T = 1.0` 对应官方架构图给出的默认值）。

![玻尔兹曼温度交互演示](docs/screenshots/08-theory-boltzmann-demo.png)

### 暗色主题

顶栏新增主题开关：默认跟随系统 `prefers-color-scheme`，选择保存在浏览器本地；也可用 `?theme=dark` / `?theme=light` 临时覆盖。主题只改 CSS 变量，不影响任何已有功能。

![暗色主题下的 EGNN 章节](docs/screenshots/09-theory-dark.png)

---

## ZAO 全景技术架构图（2D + 3D）

仓库的 [`docs/architecture/`](docs/architecture/) 目录下提供了**完全离线可用**的交互式技术架构图（支持亮/暗色切换、点击任意模块查看精确参数量与张量维度）：

### 1. 2D 全景工程架构与张量数据流
完整展示从 SMILES 标准化、`nvMolKit` / RDKit 10 构象生成、双路 `3D EGNN + 2D GIN`、64-Query 子结构池化、玻尔兹曼能量加权到 6 层 2,048 维主干 Transformer（占全模型 **90.47%** 参数）与下游三大出口的完整链路：

![ZAO 2D 全景技术架构图](docs/screenshots/05-architecture-2d.png)

👉 交互式原文件（离线双击可用）：[docs/architecture/zao_architecture_2d.html](docs/architecture/zao_architecture_2d.html)

### 2. 3D 立体技术架构 360° 旋转演示
按各层真实参数比例构建的 3D 立体模型，直观呈现前端轻量级几何编码器与后端 2.01 亿参数 6 层主干 Transformer 的体量对比及信号流动：

![ZAO 3D 立体技术架构旋转演示](docs/screenshots/06-architecture-3d-orbit.gif)

👉 交互式原文件（支持拖拽 360° 旋转、滚轮缩放、视角切换）：[docs/architecture/zao_architecture_3d.html](docs/architecture/zao_architecture_3d.html)

---

## 实验实战使用指南（6 大标准实验路线）

不知道从哪一步开始？我们编写了完整的 [**实验实战使用指南 (`EXPERIMENT_GUIDE.md`)**](docs/guides/EXPERIMENT_GUIDE.md)，配套 [`examples/data/`](examples/data/) 下的 3 个可一键运行的教学数据集（`esol_demo_24.csv`、`cns_bbb_demo_30.csv`、`demo_library.smi`）以及实验前数据体检脚本 [`examples/preflight_check.py`](examples/preflight_check.py)：

| 实验阶段 | 适用工具 | 核心目标 | 直达章节 |
| :--- | :--- | :--- | :--- |
| **Step 0 · 数据体检** | `examples/preflight_check.py` | 校验 SMILES/MW/MMFF94 覆盖率、排查盐型重复泄漏、审计骨架簇集中度 | [第 2 节：数据体检与防泄漏](docs/guides/EXPERIMENT_GUIDE.md#2-step-0数据准备与实验前体检防泄漏与域过滤) |
| **实验 1 · 探索分析** | 桌面 GUI Tab 1 | 2D 结构校验、4D 编码、余弦相似度热力图与 2D PCA 化学空间投影 | [第 3 节：4D 分子编码与空间探索](docs/guides/EXPERIMENT_GUIDE.md#3-实验-1入门--桌面端4d-分子编码与化学空间探索) |
| **实验 2 · 快速建模** | 桌面 GUI Tab 2 | 训练 `ZAORegressor` / `ZAOClassifier`（SVM + LightGBM）并预测新分子 | [第 4 节：连续性质 QSAR 建模](docs/guides/EXPERIMENT_GUIDE.md#4-实验-2桌面端连续性质-qsar-建模与新分子预测) |
| **实验 3 · 骨架划分** | 桌面 GUI Tab 3 | 对比 `generic` vs `murcko` 骨架、检查最大簇占比并导出固定划分 CSV | [第 5 节：分子骨架划分与防泄漏](docs/guides/EXPERIMENT_GUIDE.md#5-实验-3科研规范--桌面端分子骨架划分与防泄漏检查) |
| **实验 4 · 论文消融** | `rigorous_benchmark_ablation.py` | 未见骨架 Holdout、不平衡 `roc_auc` 调优、`zao=True` vs `False` 消融对比 | [第 6 节：论文级 Holdout 与消融](docs/guides/EXPERIMENT_GUIDE.md#6-实验-4论文级--cli未见骨架测试集评估与-zao-消融对比) |
| **实验 5 · 虚拟筛选** | `stream_encode_library.py` + `scaffold_hopping_screen.py` | 十万～百万级大库流式编码与 **4D 骨架跃迁虚拟筛选** | [第 7 节：大库编码与 4D 骨架跃迁](docs/guides/EXPERIMENT_GUIDE.md#7-实验-5药物发现--cli--gui大库流式编码与-4d-骨架跃迁虚拟筛选) |
| **实验 6 · 高阶 API** | Python API | 零泄漏线性探针、自定义 `FeatureUnion` 拼接蛋白/实验特征、XGBoost/PyTorch | [第 8 节：Python API 与论文核查表](docs/guides/EXPERIMENT_GUIDE.md#8-实验-6进阶--python-api线性探针自定义特征拼接与论文核查表) |

---

## 能力边界与使用限制

在将本工作台用于科研或实际项目前，建议先了解 **ZAO 模型本身的边界** 与 **当前桌面工作台 (v1) 的功能范围**：

### 1. ZAO 模型本身的物理与定位限制
- **分子化学域硬性过滤**（不满足的分子无法生成 4D 表征，对应行返回 `NaN`）：
  | 约束项 | 限制范围 | 说明 |
  | :--- | :--- | :--- |
  | **分子量** | `100 < MW < 1,000 Da` | 严格开区间；超轻小分子片段与大分子多肽/PROTAC 会被跳过 |
  | **总原子数** | 含显式氢 `≤ 100` | 超过 100 个原子（含氢）无法送入模型 |
  | **力场参数** | 必须支持 **MMFF94** | 部分金属有机配合物、含硼化合物或特殊元素缺少参数会返回 `NaN` |
  | **构象能量** | `[-300, 3000] kcal/mol` | 能量异常或无法嵌入 3D 构象的分子会被拒绝 |
  | **标准化规则** | 自动提取最大母核并去盐中和 | 同一化合物的不同盐型会被映射为同一个标准分子 |
- **模型定位边界**：ZAO 是**冻结参数的纯小分子 4D 表征基座**，不包含蛋白靶点 3D 口袋信息（不是分子对接或复合物共折叠模型），也不做分子生成或端到端微调。
- **GPU 构象非比特级可复现**：`nvMolKit` 在 GPU 上生成构象存在微小随机性，同一分子两次运行得到的 Embedding 会有极细微差异。做严格消融或横向对比时，务必**只编码一次并复用 `.npy` 文件**。
- **许可协议约束**：`syntheticgestalt/zao` 采用 **SG-TVAR-1.0** 协议，仅限内部技术评估与学术研究，**不可对外再分发权重/表征或直接用于商业生产**。

### 2. 当前图形化工作台 (v1) 的功能边界
> **重要说明**：工作台对 ZAO **核心 4D 表征精度零缩水**——加载的是完整的 2.23 亿参数 FP32 原始权重，且在 WSL2 模式下直接调用官方同款 `nvMolKit` GPU 构象管线（调小 `batch_size=16` 仅控制显存，不影响结果精度）。但在工作流完整度上，当前界面（v0.4）存在以下 5 项边界：

| 维度 | 当前桌面工作台 (v0.4) | 原生 Python / 进阶脚本能力 |
| :--- | :--- | :--- |
| **输入规模** | 通过浏览器文本框/上传读取，适合 **几十～几千个分子** | 通过 `ZAOTransformer.stream()` 流式编码 **10 万～100 万级分子库**，内存恒定 |
| **评估指标与概率** | 固定使用模型默认 `scoring`，仅返回类别标签 | 可指定 `scoring="roc_auc"` / `"average_precision"`（不平衡数据集必备），并输出 `predict_proba` 排序概率 |
| **严谨泛化评估** | 训练页 Parity Plot 展示的是训练集内拟合度（需看 CV 分数判断泛化） | 支持在**未见骨架 Holdout 测试集**上评估 $R^2$ / RMSE / Spearman $r$ / ROC-AUC，并一键对比 `zao=True` vs `zao=False` 消融基线 |
| **调参控制与缓存** | 固定常用超参，界面未暴露时间预算与特征磁盘缓存 | 支持 `timeout`（限时调参）、`random_state`（可复现）与 `cache_dir`（构象与 Mordred 特征磁盘缓存复用） |
| **高级下游任务** | 内置 `SVM + LightGBM` 投票；v0.4 起提供余弦相似性检索、k-means 聚类与 MaxMin 挑选界面（单库 ≤ 20 万行，聚类默认抽样 4,000），但没有 ECFP 2D 对照的骨架跃迁筛选 | 支持基于 `.npy` 库的 **4D 骨架跃迁虚拟筛选**、自定义时间/Assay 分组 `groups`，以及与外部特征拼接喂给 XGBoost / PyTorch MLP |

### 3. 硬件与精度配置建议

| 硬件条件 | 推荐运行路线 | 安全默认参数 |
| :--- | :--- | :--- |
| **RTX 2080 8GB（Turing 架构，CC 7.5）+ 16GB 内存** | 小批量走 Windows；千级以上走 WSL2 `nvMolKit` | `batch_size=16`、`chunk_size=200` (WSL2) / `500` (Win)、`n_jobs=4`（强制 FP32） |
| **RTX 3090 / 4090 / A100 / H100（CC ≥ 8.0，24GB+ 显存）** | WSL2 / Linux 原生 `zao[gpu]` | 自动开启原生 `bfloat16` 加速，可放宽至 `batch_size=128~256`、`chunk_size=2000~10000` |

---

## 发挥 ZAO 全部实力的进阶方案（Full-Power Recipes）

为了补齐上述 v1 界面的全部能力边界，仓库的 [`examples/`](examples/) 目录提供了 4 个开箱即用的满血脚本与 [`examples/data/`](examples/data/) 教学数据集，配合下述方案即可发挥 ZAO 的 100% 实力：

### 方案 0：实验前数据体检与盐型去重（防泄漏必备）
使用 [`examples/preflight_check.py`](examples/preflight_check.py) 一键检查化学域通过率、盐型/中和碰撞重复与骨架分布：
```powershell
.\.venv\Scripts\python.exe examples\preflight_check.py `
  --input examples\data\esol_demo_24.csv --smiles-col smiles --target-col logS
```

### 方案 1：十万～百万级分子库全 GPU 流式编码
使用 [`examples/stream_encode_library.py`](examples/stream_encode_library.py)（基于 `ZAOTransformer.stream()` + `numpy.memmap`），在 **WSL2 全 GPU 环境**下以恒定内存流式编码超大 `.smi` / `.csv` 库：
```bash
# 在 WSL2 Ubuntu 中运行（启用 nvMolKit GPU 构象 + RTX 2080 GPU 推理）
~/zao-workspace/.venv/bin/python examples/stream_encode_library.py \
  --input /mnt/c/path/to/library.smi \
  --output-prefix /mnt/c/path/to/library_zao \
  --backend gpu --batch-size 16 --chunk-size 200 --n-jobs 4
```
也可以直接调用 ZAO 自带的命令行流式工具：`zao encode library.smi -o embeddings.npy`。

### 方案 2：满血严谨科研建模与消融对比
使用 [`examples/rigorous_benchmark_ablation.py`](examples/rigorous_benchmark_ablation.py)，严格划分**未见骨架测试集（Holdout）**（分类任务自动使用 `StratifiedGroupKFold` 保持类别均衡），开启特征磁盘缓存、不平衡指标调优、1,613 维 Mordred 全量描述符以及 `ZAO + 经典特征` vs `仅经典特征 (zao=False)` 的消融实验：
```powershell
# 可直接用内置 30 分子分类教学集体验（真实科研请替换为你的数据集并设 --n-trials 50~100）
.\.venv\Scripts\python.exe examples\rigorous_benchmark_ablation.py `
  --csv examples\data\cns_bbb_demo_30.csv --smiles-col smiles --target-col bbb_class `
  --task classification --scoring roc_auc --n-trials 5 --cv 5 `
  --ablation --cache-dir .zao_cache `
  --batch-size 16 --n-jobs 4 --save-model models\bbb_ablation.joblib --save-preds outputs\bbb_holdout_preds.csv
```
*(若做时间划分或按实验批次划分，可额外传入 `--group-col assay_batch`。)*

### 方案 3：4D 构象骨架跃迁虚拟筛选（Scaffold Hopping / Hit Expansion）
拿到已知活性苗头化合物（Hit）后，使用 [`examples/scaffold_hopping_screen.py`](examples/scaffold_hopping_screen.py) 在方案 1 编码好的大库 `.npy` 中检索 **ZAO 4D 余弦相似度高（≥ 0.70）但 ECFP4 2D Tanimoto 相似度低（≤ 0.35）** 的新骨架候选分子：
```powershell
.\.venv\Scripts\python.exe examples\scaffold_hopping_screen.py `
  --query "CC(=O)Oc1ccccc1C(=O)O" `
  --library-npy library_zao.npy --library-index library_zao_index.csv `
  --top-k 20 --output-csv outputs\scaffold_hopping_hits.csv
```

### 方案 4：多模态特征拼接与自定义下游模型
将 ZAO 输出的 2,048 维 4D 向量与你的蛋白特征、细胞表型特征或实验条件向量拼接，喂给 XGBoost / CatBoost / PyTorch 多任务网络：
```python
import numpy as np
from zao import ZAOTransformer

zao = ZAOTransformer(device="cuda", batch_size=16, chunk_size=200, n_jobs=4)
X_zao = zao.transform(smiles_list)            # (N, 2048)
X_multi = np.hstack([X_zao, X_protein_assay]) # 拼接外部多模态特征后送入任意下游模型
```

### 方案 5：何时用桌面工作台 vs 何时用进阶脚本？
- **日常探索（几十～几千分子结构预览、快速编码、PCA/热力图、骨架划分、模型推理）** → 直接双击桌面 **`ZAO 分子工作台`**。
- **大规模/论文级实验（>1 万分子编码、不平衡分类 ROC-AUC、消融对比、4D 虚拟筛选、特征拼接）** → 使用 `examples/` 下的对应脚本。

---

## 硬件与安全参数说明（以 RTX 2080 8GB + 16GB 内存为例）

- 计算能力 `< 8.0` 的 GPU（如 Turing 架构 RTX 2080）在 ZAO 中以 **FP32** 精度运行，默认 `batch_size=256` 容易显存溢出。本工作台默认锁定安全参数：**`batch_size=16`**、**`chunk_size=200`（WSL2）/ `500`（Windows）**、**`n_jobs=4`**，并在训练时默认关闭耗时且占内存的 Mordred 描述符（可按需勾选开启）。

---

## 快速安装与使用

### 1. 获取 Hugging Face 权重权限
ZAO 模型权重（`syntheticgestalt/zao`）采用 `SG-TVAR-1.0` 协议，需先在 [Hugging Face 模型页](https://huggingface.co/syntheticgestalt/zao) 同意协议，再登录本地 CLI：
```powershell
hf auth login
```

### 2. 安装 Windows 原生环境（必需）
推荐使用 [`uv`](https://docs.astral.sh/uv/)（Python 3.12）：
```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe --torch-backend=cu128 torch zao
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 3. 安装 WSL2 全 GPU 后端（可选，适合大批量构象加速）
在 WSL2 Ubuntu 中（需 Python 3.11–3.14）：
```bash
mkdir -p ~/zao-workspace
uv venv --python 3.12 ~/zao-workspace/.venv
uv pip install --python ~/zao-workspace/.venv/bin/python --torch-backend=cu128 torch "zao[gpu]"
```

### 4. 创建桌面快捷方式并启动
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\create_shortcut.ps1
```
运行后会在桌面生成 **`ZAO 分子工作台.lnk`**，双击即可启动独立应用窗口；也可直接用命令启动调试：
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```

---

## macOS 安装与启动

ZAO 分子工作台同样支持在 **macOS**（Apple Silicon / Intel）上运行。由于 WSL2 与 `nvMolKit` 是 Windows 专属组件，macOS 上没有「全 GPU 引擎」选项——顶栏会自动隐藏/禁用 WSL2 按钮，固定使用**本机引擎**：Apple Silicon 上 PyTorch 会自动走 **MPS**（Metal）加速，Intel Mac 则使用 CPU 推理，RDKit 构象生成本身一直是 CPU 多线程，不受影响。

### 1. 安装 Python 环境（必需）
推荐使用 [`uv`](https://docs.astral.sh/uv/)（Python 3.12）：
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python3 torch zao
uv pip install --python .venv/bin/python3 -r requirements.txt
```

项目位于 **exFAT 外接盘**时，macOS 可能生成 `._numba` 等 AppleDouble 元数据文件，导致 `uv pip install` 的 wheel `RECORD` 校验失败。可以在新建的虚拟环境中使用 `pip` 安装依赖，或把项目放到 APFS 卷上。[uv #18790](https://github.com/astral-sh/uv/issues/18790)

```bash
.venv/bin/python3 -m ensurepip
.venv/bin/python3 -m pip install --no-compile torch -r requirements.txt
```

### 2. 创建桌面快捷方式并启动
```bash
bash scripts/create_shortcut_mac.sh
```
运行后会在桌面生成 **`ZAO 分子工作台.command`**，双击即可启动独立应用窗口（首次运行若被系统阻止，请在「系统设置 → 隐私与安全性」中允许打开）；也可直接用命令启动调试：
```bash
.venv/bin/python3 -m uvicorn app.server:app --host 127.0.0.1 --port 8765
```
或直接运行跨平台启动器（等价于 Windows 的 `launch_zao_ui.pyw`）：
```bash
.venv/bin/python3 launch_zao_ui_mac.py
```

---

## 开发环境自检与 CI

装好依赖后，先跑一次跨平台冒烟测试，确认 ZAO 能在本机把 3 个分子编码成 2,048 维向量：

```bash
python smoke_test.py                 # 自动选择 CUDA → Apple MPS → CPU
python smoke_test.py --device cpu    # 显式指定设备
```

脚本会打印 PyTorch / ZAO 版本、实际使用的设备、编码耗时与 L2 范数，并断言输出形状为 `(3, 2048)` 且不含 NaN / Inf。macOS 无需 CUDA：Apple Silicon 自动走 MPS，Intel Mac 回退 CPU；WSL2 专属的 `nvMolKit` 不可用时只提示、不报错。

仓库还带一组零依赖单元测试与轻量 CI（[`.github/workflows/ci.yml`](.github/workflows/ci.yml)），每次 push / PR 在 **Ubuntu + Windows** 自动执行语法编译、单元测试、文档链接与环境体检，不需要安装 torch / ZAO 或下载权重。macOS arm64 托管 runner 池容量波动较大，改由 [`.github/workflows/macos-arm64.yml`](.github/workflows/macos-arm64.yml) **每周定时 + 手动触发**跑同一套门禁：

```bash
python -m unittest discover -s tests -v
```

原理页另有专门的结构测试 [`tests/test_theory_panel.py`](tests/test_theory_panel.py)：用 Node（Ubuntu / Windows runner 自带）加载 `theory.js`，逐个解析 MathML，检查标签结构、徽章类型、锚点、跳转按钮，以及「源码定位」里引用的函数是否真实存在；本机没装 `node` 时这些用例会自动跳过，不会让测试失败。

**真实编码冒烟**（需要 `torch` + `zao` + HF 权重）放在同一条 arm64 工作流的 `real-smoke` job：它安装依赖、下载约 890 MB 的 `syntheticgestalt/zao` 权重，并执行 `python smoke_test.py --device auto`（Apple Silicon 上自动选 MPS）。前提是仓库 secret `HF_TOKEN`，且该 token 所属账号已在 Hugging Face 接受 `SG-TVAR-1.0` 协议；**未配置时该 job 会打印明确的跳过提示，而不是让 CI 变红**。权重首次下载后会缓存，手动触发时可用 `device` 输入强制 `mps` / `cpu` 定位问题。

---

## 文档与工程资源

| 我想…… | 去这里 |
| --- | --- |
| 按 6 条标准路线做实验 | [实验实战使用指南](docs/guides/EXPERIMENT_GUIDE.md) · [English Guide](docs/guides/EXPERIMENT_GUIDE.en.md) |
| 联合运行 EGMOF 逆向生成与配体 ZAO 筛选 | [EGMOF 联合集成指南](docs/guides/EGMOF_INTEGRATION.md) |
| 用 Python 直接调后端 / 查字段 | [后端 API 速查](docs/API_REFERENCE.md) |
| 报错了，按症状排查 | [故障排查手册](docs/TROUBLESHOOTING.md) |
| 改代码、加端点 | [开发者手册](docs/DEVELOPMENT.md) · [贡献指南](CONTRIBUTING.md) |
| 跑 CLI 进阶脚本 | [examples/ 速查](examples/README.md) |
| 看版本变化 | [更新日志](CHANGELOG.md) |
| 看 2D / 3D 交互式架构图 | [docs/architecture/](docs/architecture/) |
| 查每一步背后的原理与公式 | 应用内「原理与公式」标签页 · [THEORY.md](docs/THEORY.md) |
| 引用本项目 | [CITATION.cff](CITATION.cff) |

发现链接失效或文档与代码不一致，欢迎按 [Issue 模板](.github/ISSUE_TEMPLATE/bug_report.md) 反馈；CI 会自动检查所有 Markdown 的相对链接。

---

## 协议与声明

- 本仓库中的工作台前端、FastAPI 后端与启动器代码采用 **MIT License** 开源（见 [LICENSE](LICENSE)）。
- 本仓库**不包含**也不再分发 `zao` 软件包或预训练模型权重；[`syntheticgestalt/zao`](https://huggingface.co/syntheticgestalt/zao) 的代码与权重归 SyntheticGestalt 所有，使用时需遵守其 **SG-TVAR-1.0** 协议条款。
