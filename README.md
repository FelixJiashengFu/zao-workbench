# ZAO 分子工作台 (ZAO Molecular Workbench)

为 **SyntheticGestalt ZAO**（4D 多构象小分子基础模型）打造的本地桌面图形化工作台，提供无黑框独立应用窗口体验，并支持 **Windows 原生引擎** 与 **WSL2 `nvMolKit` 全 GPU 引擎** 一键切换。

---

## 核心特性

1. **双引擎调度与显存保护**
   - **Windows 原生引擎**：RDKit CPU 多线程构象生成 + NVIDIA CUDA 神经网络推理。
   - **WSL2 全 GPU 引擎**：通过 WSL2 Ubuntu 调用 `nvMolKit` 在 GPU 上并行生成 3D 构象并直接推理。
   - **自动显存互斥**：切换至 WSL2 引擎时自动卸载 Windows 侧驻留的模型缓存并清理 CUDA 显存；顶栏提供实时 RTX 显存/温度、系统可用内存监控，以及 **`释放显存`** / **`关闭服务`** 按钮。

2. **四大功能模块**
   - **分子编码与分析**：支持预设示例、导入 `.csv`/`.smi` 或粘贴 SMILES；实时渲染 RDKit 2D 结构并校验分子量 (`100 ~ 1000 Da`)、含氢原子数 (`≤ 100`) 与 MMFF94 力场参数；编码后输出 2,048 维 `.npy` / `.csv`，并绘制交互式 **余弦相似度热力图** 与 **2D PCA 化学空间投影**。
   - **性质预测建模 (`ZAORegressor` / `ZAOClassifier`)**：支持导入 CSV 或一键载入内置 **24 分子 ESOL 水溶性示例**，基于骨架交叉验证与 Optuna 自动调参训练融合模型（SVM + LightGBM），并支持加载 `models/` 中已保存的模型预测新分子。
   - **骨架划分工具 (`scaffold_groups`)**：支持 `generic`（碳骨架）与 `murcko`（保留杂原子与键级）对比，执行 `GroupKFold` 或 `GroupShuffleSplit`，展示 Top 骨架 2D 结构与最大簇占比并导出 CSV。
   - **环境与文件管理**：集中查看双引擎状态、本地模型列表与 `outputs/` 输出文件。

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

## 协议与声明

- 本仓库中的工作台前端、FastAPI 后端与启动器代码采用 **MIT License** 开源（见 [LICENSE](LICENSE)）。
- 本仓库**不包含**也不再分发 `zao` 软件包或预训练模型权重；[`syntheticgestalt/zao`](https://huggingface.co/syntheticgestalt/zao) 的代码与权重归 SyntheticGestalt 所有，使用时需遵守其 **SG-TVAR-1.0** 协议条款。
