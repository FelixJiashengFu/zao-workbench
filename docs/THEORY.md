# 原理与公式 · Theory & Formulas

> **English summary** — This page is the Markdown twin of the in-app **「原理与公式」** tab (Tab 5 of the workbench, rendered offline with native MathML). It walks through the maths behind every step: conformer generation (ETKDGv3 + MMFF94), the EGNN / GIN dual-branch encoder, 64-query pooling, Boltzmann-weighted ensemble aggregation, PCA / cosine geometry, scaffold-grouped splitting, SVM + LightGBM soft voting with Optuna TPE, evaluation metrics, scaffold-hopping criteria, EGMOF diffusion sampling and `[Lr]` linker capping. Formulas are plain LaTeX so GitHub renders them directly.

在桌面工作台里点开 **「原理与公式」** 标签页，可以看到同样的内容，并带有一个可拖动温度的玻尔兹曼权重交互演示。本页是给 GitHub 读者的文字版。

## 如何读：三种来源徽章

每个公式都标注了它的可信度来源，请按徽章决定能否直接引用：

| 徽章 | 含义 | 能否当作「本仓库实现」引用 |
| :--- | :--- | :--- |
| 🟢 **与代码一致** | 与本仓库源码逐项对应，章末「源码定位」可核对 | ✅ 可以 |
| 🔵 **标准形式** | 教科书 / 原论文的标准写法；ZAO 或第三方库按此思路实现，工程细节以其源码为准 | ⚠️ 引用原论文而不是本仓库 |
| 🟠 **依架构图整理** | 依据官方 2D 架构图与文档整理的示意形式，**不是 `zao` 包源码的逐行转写** | ❌ 不可以 |

> ZAO 模型内部的实现以官方 [`zao` 包](https://huggingface.co/syntheticgestalt/zao) 为准。发现本页与代码不一致，欢迎按 [Issue 模板](../.github/ISSUE_TEMPLATE/bug_report.md) 反馈。

## 目录

0. [总览：四级流水线](#0-总览四级流水线)
1. [化学域硬约束与标准化](#1-化学域硬约束与标准化)
2. [构象生成与 MMFF94 力场](#2-构象生成与-mmff94-力场)
3. [3D 分支：等变图神经网络 EGNN](#3-3d-分支等变图神经网络-egnn)
4. [2D 分支：图同构网络 GIN](#4-2d-分支图同构网络-gin)
5. [64-Query 子结构交叉注意力](#5-64-query-子结构交叉注意力)
6. [RBF 距离偏置注意力](#6-rbf-距离偏置注意力)
7. [玻尔兹曼加权与系综 Transformer](#7-玻尔兹曼加权与系综-transformer)
8. [表征几何：范数、余弦、PCA](#8-表征几何范数余弦pca)
9. [骨架划分与数据泄漏控制](#9-骨架划分与数据泄漏控制)
10. [下游建模：SVM + LightGBM + Optuna](#10-下游建模svm--lightgbm--optuna)
11. [评价指标](#11-评价指标)
12. [4D 骨架跃迁虚拟筛选](#12-4d-骨架跃迁虚拟筛选)
13. [EGMOF 条件扩散与 WMSE](#13-egmof-条件扩散与-wmse)
14. [`[Lr]` 封端化学与置信度](#14-lr-封端化学与置信度)
15. [显存、精度与批大小](#15-显存精度与批大小)
16. [参考文献](#16-参考文献)

---

## 0. 总览：四级流水线

```mermaid
flowchart LR
    S["SMILES<br/>标准化 + 化学域过滤"] --> C["STAGE 0<br/>ETKDGv3 + MMFF94<br/>K = 10 个 3D 构象"]
    C --> E["STAGE 1 · 单构象双路编码<br/>3D EGNN ⊕ 2D GIN<br/>64-Query 池化 → RBF 距离 Transformer<br/>19.13 M · 8.59%"]
    E --> A["STAGE 2 · 系综聚合<br/>玻尔兹曼加权 + 6 层 Transformer<br/>203.57 M · 91.41%"]
    A --> Z["z ∈ ℝ²⁰⁴⁸"]
    Z --> D1["余弦 / PCA"]
    Z --> D2["QSAR：SVM + LightGBM"]
    Z --> D3["骨架跃迁筛选"]
    Z --> D4["多模态拼接"]
```

🟠 **整体映射**

$$
f:\ \text{SMILES}\ \longrightarrow\ \{\mathcal{C}_k\}_{k=1}^{K}\ \longrightarrow\ \mathbf{z}\in\mathbb{R}^{2048}
$$

同一分子的 $K=10$ 个构象共享**一个**输出向量——这就是「4D」：表征的是构象分布，而不是某个刚性构象。

| 部分 | 参数量 | 占比 |
| :--- | ---: | ---: |
| 6 层系综 Transformer（STAGE 2 主层） | 201.46 M | 90.47 % |
| 3 层 RBF 距离子结构 Transformer | 15.76 M | 7.08 % |
| 投影 / Query / Norm 层 | 2.53 M | 1.13 % |
| 3 层 3D EGNN | 2.48 M | 1.11 % |
| 3 层 2D GIN | 0.47 M | 0.21 % |
| **合计** | **222,692,486** | **100 %** |

🟢 **FP32 权重体积**：$222{,}692{,}486\times 4\ \text{B}=890{,}769{,}944\ \text{B}\approx 890\ \text{MB}$。

---

## 1. 化学域硬约束与标准化

🟢 **可编码判据**（`app/server.py · inspect_single_molecule()` 即时检查前三项；能量窗口由 ZAO 在构象生成阶段强制）：

$$
\text{eligible}(m)\iff
\big(100<\text{MW}<1000\big)\ \wedge\
\big(N_{\text{atoms+H}}\le 100\big)\ \wedge\
\big(\text{MMFF94 参数存在}\big)\ \wedge\
\big(E\in[-300,\,3000]\ \text{kcal/mol}\big)
$$

不满足的分子，对应行返回 `NaN`，而不是悄悄给出一个不可信的向量。

> ⚠️ **不同盐型会塌缩成同一个分子。** SMILES 先被标准化（提取最大母核、去盐并中和），盐酸盐、钠盐与游离碱映射到同一个标准分子。若同一化合物的多种盐型被分到训练集与测试集两侧，就是隐蔽的数据泄漏——`examples/preflight_check.py` 排查的正是这类盐型重复。

---

## 2. 构象生成与 MMFF94 力场

STAGE 0 是**经典物理**而非神经网络：ETKDGv3 距离几何采样 $K=10$ 个构象，MMFF94 最多 1000 步最小化并按能量排序。GPU（WSL2 `nvMolKit`）与 CPU（RDKit 多线程）路径算的是同一套物理。

🔵 **MMFF94 总能量**（Halgren, 1996）

$$
E_{\text{MMFF}}=E_{B}+E_{A}+E_{BA}+E_{OOP}+E_{T}+E_{vdW}+E_{Q}
$$

🔵 **键伸缩项**（含三次、四次修正）

$$
E_B=143.9325\,\frac{k_b}{2}\,\Delta r^{2}\Big(1+c_s\Delta r+\tfrac{7}{12}c_s^{2}\Delta r^{2}\Big),\qquad \Delta r=r-r_0,\ \ c_s=-2\ \text{Å}^{-1}
$$

🔵 **静电项**（带缓冲）

$$
E_Q=332.0716\sum_{i<j}\frac{q_i\,q_j}{D\,\big(R_{ij}+\delta\big)^{n}},\qquad \delta=0.05\ \text{Å},\ n=1\ (\text{常数介电})
$$

MMFF 局部电荷 $q_i$ 同时作为原子特征送入 STAGE 1。

🔵 **构象差异度（重原子 RMSD）**

$$
\text{RMSD}(A,B)=\sqrt{\frac{1}{N_{\text{heavy}}}\min_{\mathbf{R},\mathbf{t}}\sum_{i=1}^{N_{\text{heavy}}}\big\|\mathbf{x}_i^{A}-(\mathbf{R}\mathbf{x}_i^{B}+\mathbf{t})\big\|^{2}}
$$

官方架构图记录：预训练语料中同分子构象间的平均重原子 RMSD 约 1.81 Å。

> ⚠️ `nvMolKit` 的 GPU 构象**不是比特级可复现**的。做严格消融或横向对比时，只编码一次并复用 `.npy`。

---

## 3. 3D 分支：等变图神经网络 EGNN

3 层 EGNN（2.48 M 参数，hidden = 256，$k=16$ 近邻，基于 `egnn-pytorch`）。以下为 Satorras 等（2021）的标准形式，`egnn-pytorch` 在此之上有工程变体。

🔵 **边消息**（只用距离的平方，旋转不变）

$$
\mathbf{m}_{ij}=\varphi_e\!\Big(\mathbf{h}_i,\ \mathbf{h}_j,\ \|\mathbf{x}_i-\mathbf{x}_j\|^{2},\ a_{ij}\Big)
$$

🔵 **坐标更新**（等变）与 **节点更新**（不变）

$$
\mathbf{x}_i'=\mathbf{x}_i+C\sum_{j\ne i}(\mathbf{x}_i-\mathbf{x}_j)\,\varphi_x(\mathbf{m}_{ij}),\qquad
\mathbf{m}_i=\sum_{j\in\mathcal{N}(i)}\mathbf{m}_{ij},\qquad
\mathbf{h}_i'=\varphi_h(\mathbf{h}_i,\mathbf{m}_i)
$$

🔵 **等变性约束**：对任意 $\mathbf{R}\in O(3)$ 与平移 $\mathbf{t}$，

$$
f(\mathbf{R}\mathbf{x}+\mathbf{t},\mathbf{h})=\big(\mathbf{R}f_{\mathbf{x}}(\mathbf{x},\mathbf{h})+\mathbf{t},\ f_{\mathbf{h}}(\mathbf{x},\mathbf{h})\big)
$$

$k=16$ 近邻截断把复杂度从 $O(N^2)$ 降到 $O(Nk)$。输入：7 维原子特征 + 9 维局部几何（手性、键角、二面角）+ 5 类键边。

---

## 4. 2D 分支：图同构网络 GIN

3 层 GIN（0.47 M 参数）只看分子图，对每个分子**只算一次**，再广播给 10 个构象。

🔵 **GIN 聚合**（Xu et al., 2019）

$$
\mathbf{h}_v^{(k)}=\text{MLP}^{(k)}\!\Big(\big(1+\epsilon^{(k)}\big)\mathbf{h}_v^{(k-1)}+\sum_{u\in\mathcal{N}(v)}\mathbf{h}_u^{(k-1)}\Big)
$$

求和聚合配合可学习的 $\epsilon$，使其区分能力达到 1-WL 图同构检验的上界。

---

## 5. 64-Query 子结构交叉注意力

🟠 **交叉注意力池化**

$$
\mathbf{Z}=\text{softmax}\!\Big(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}}\Big)\mathbf{V},\qquad
\mathbf{Q}=\mathbf{S}\mathbf{W}_q,\ \ \mathbf{K}=\mathbf{H}\mathbf{W}_k,\ \ \mathbf{V}=\mathbf{H}\mathbf{W}_v
$$

$\mathbf{S}\in\mathbb{R}^{64\times d}$ 是 64 个正交初始化的可学习 Query，$\mathbf{H}$ 是 EGNN 与 GIN 拼接后的原子特征；输出行数恒为 64，与原子数无关。

🟠 **子结构质心与距离矩阵（示意）**

$$
\mathbf{c}_q=\sum_i a_{qi}\,\mathbf{x}_i,\qquad D_{qp}=\|\mathbf{c}_q-\mathbf{c}_p\|
$$

官方文档只写明「同步计算 64 个子结构 3D 质心与两两欧氏距离 (64×64)」；用注意力权重加权只是其中一种自然写法，具体以 `zao` 源码为准。

---

## 6. RBF 距离偏置注意力

🟠 **高斯 RBF 距离展开**（16 个中心，0 ~ 20 Å）

$$
\psi_k(d)=\exp\!\Big(-\frac{(d-\mu_k)^2}{2\sigma^2}\Big),\qquad k=1,\dots,16
$$

🟠 **带距离偏置的注意力（示意）**

$$
\mathbf{A}=\text{softmax}\!\Big(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_k}}+\mathbf{B}\Big),\qquad B_{qp}=\sum_{k=1}^{16}w_k\,\psi_k(D_{qp})
$$

3 层 Transformer（$d=1024$，8 头，15.76 M 参数）后取 `[CLS]`：每个构象得到一个 1,024 维向量，形状 $(B,10,1024)$。

---

## 7. 玻尔兹曼加权与系综 Transformer

🟠 **能量加权**（官方架构图：$T=1.0$）

$$
w_k=\frac{\exp\!\big(-(E_k-E_{\min})/T\big)}{\sum_{j=1}^{K}\exp\!\big(-(E_j-E_{\min})/T\big)}
$$

减去 $E_{\min}$ 只为数值稳定。$T\to0$ 只保留最低能构象，$T\to\infty$ 退化为等权平均。工作台里的交互演示可以拖动 $T$ 直观看到这一点。

🟠 **系综 Transformer**：先用 $\mathbf{W}_p\in\mathbb{R}^{2048\times1024}$ 升维（$1024\times2048+2048=2{,}099{,}200$ 参数，对应架构图的 2.10 M），再与可学习的 `[CLS]` 一起过 6 层 Post-Norm Transformer，得到 $\mathbf{z}\in\mathbb{R}^{2048}$。

🔵 **Post-Norm 残差块**与 **GELU**

$$
\mathbf{h}'=\text{LN}\big(\mathbf{h}+\text{MHA}(\mathbf{h})\big),\quad
\mathbf{h}''=\text{LN}\big(\mathbf{h}'+\text{FFN}(\mathbf{h}')\big),\qquad
\text{GELU}(x)=x\,\Phi(x)=\frac{x}{2}\Big[1+\text{erf}\!\Big(\frac{x}{\sqrt2}\Big)\Big]
$$

🟢 **把「90.47%」算出来**（PyTorch 标准 `TransformerEncoderLayer`，$d=2048$，$d_{ff}=4096$）：

$$
P_{\text{layer}}=\underbrace{4d^2+4d}_{\text{QKVO}}+\underbrace{2d\,d_{ff}+d_{ff}+d}_{\text{FFN}}+\underbrace{4d}_{2\times\text{LN}}=33{,}576{,}960
$$

$$
6\times33{,}576{,}960=201{,}461{,}760\approx201.46\ \text{M}\ \Longrightarrow\ \frac{201{,}461{,}760}{222{,}692{,}486}\approx90.47\%
$$

与官方架构图标注精确吻合：九成以上的容量花在「如何融合构象系综」，而不是「如何读懂单个构象」。

---

## 8. 表征几何：范数、余弦、PCA

三个公式都在 `app/server.py` 里用 NumPy 直接实现。

🟢 **L2 范数**（明细表的「L2 范数」列）

$$
\|\mathbf{z}\|_2=\sqrt{\sum_{i=1}^{2048}z_i^{2}}
$$

🟢 **余弦相似度**（热力图；`compute_cosine_matrix()`）

$$
\cos(\mathbf{u},\mathbf{v})=\frac{\mathbf{u}^{\top}\mathbf{v}}{\|\mathbf{u}\|\,\|\mathbf{v}\|}\in[-1,1]
$$

先把每行单位化（范数 < 1e-12 的行除以 1 避免除零），再做 Gram 矩阵乘法 `unit @ unit.T`，最后 clip 到 $[-1,1]$。热力图最多取前 60 个有效分子。

🟢 **PCA**（2D 化学空间投影；`compute_pca_2d()`）

$$
\mathbf{X}_c=\mathbf{X}-\mathbf{1}\boldsymbol{\mu}^{\top}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^{\top},\qquad
\mathbf{Z}=\mathbf{X}_c\mathbf{V}_{2},\qquad
r_i=\frac{\sigma_i^{2}}{\sum_j\sigma_j^{2}}
$$

直接对中心化矩阵做 SVD，取右奇异矩阵前两列 $\mathbf{V}_2$ 投影；$r_i$ 是图上 PC1 / PC2 的百分比。

> ⚠️ 2,048 维压到 2 维，两个主成分的解释方差之和通常远低于 100%。**PCA 图上的距离只能定性参考，定量判断请用余弦相似度。**

---

## 9. 骨架划分与数据泄漏控制

🔵 **Bemis-Murcko 骨架**（Bemis & Murcko, 1996）：删除所有侧链，保留环系与连接环系的链。`murcko` 保留杂原子与键级；`generic` 进一步把所有原子换成碳、所有键换成单键，更严格。无环分子骨架为空，界面显示 `(Acyclic)`。

🟢 **分组约束**（`GroupKFold` / `GroupShuffleSplit(random_state=42)`）

$$
\forall\, i,j:\ \ \mathcal{S}(m_i)=\mathcal{S}(m_j)\ \Longrightarrow\ \text{fold}(i)=\text{fold}(j)
$$

独特骨架数少于折数时，后端直接报错而不是悄悄降级。

🟢 **最大簇占比**（界面指标）

$$
\rho_{\max}=\frac{\max_s\ \big|\{\,i:\ \mathcal{S}(m_i)=s\,\}\big|}{N}\times100\%
$$

---

## 10. 下游建模：SVM + LightGBM + Optuna

`ZAORegressor` / `ZAOClassifier`：**特征拼接 → 两个基学习器 → 软投票**，超参由 Optuna 搜索，评分用骨架分组交叉验证。勾选「自动优选特征块」时，每个特征块（ZAO、ECFP4、MACCS、Mordred 等）是否启用也作为离散超参被搜索。

🔵 **ε-不敏感支持向量回归**与 **RBF 核**

$$
\min_{\mathbf{w},b,\boldsymbol{\xi}}\ \tfrac12\|\mathbf{w}\|^2+C\sum_{i=1}^{n}(\xi_i+\xi_i^{*})\quad
\text{s.t.}\ \ |y_i-f(\mathbf{x}_i)|\le\varepsilon+\xi_i,\qquad
K(\mathbf{x},\mathbf{x}')=\exp\!\big(-\gamma\|\mathbf{x}-\mathbf{x}'\|^{2}\big)
$$

🔵 **LightGBM**：第 $t$ 棵树的二阶近似目标、最优叶子权重与分裂增益（Ke et al., 2017）

$$
\mathcal{L}^{(t)}\simeq\sum_{i=1}^{n}\Big[g_i f_t(\mathbf{x}_i)+\tfrac12 h_i f_t^{2}(\mathbf{x}_i)\Big]+\Omega(f_t),\qquad
w_j^{*}=-\frac{G_j}{H_j+\lambda}
$$

$$
\text{Gain}=\tfrac12\Big[\frac{G_L^{2}}{H_L+\lambda}+\frac{G_R^{2}}{H_R+\lambda}-\frac{(G_L+G_R)^{2}}{H_L+H_R+\lambda}\Big]-\gamma
$$

另有 GOSS、EFB 与 leaf-wise 生长加速。

🔵 **软投票**

$$
\hat y=\sum_m\alpha_m\hat y_m,\qquad p(c\mid\mathbf{x})=\sum_m\alpha_m\,p_m(c\mid\mathbf{x})
$$

🔵 **Optuna TPE**（Bergstra et al., 2011）

$$
p(\mathbf{x}\mid y)=\begin{cases}\ell(\mathbf{x}) & y<y^{*}\\ g(\mathbf{x}) & y\ge y^{*}\end{cases},\qquad
\text{EI}(\mathbf{x})\ \propto\ \frac{\ell(\mathbf{x})}{g(\mathbf{x})}
$$

> ⚠️ 训练页 Parity Plot 画的是**训练集内**拟合。判断泛化请看 CV 分数；论文级指标请用 `examples/rigorous_benchmark_ablation.py` 在未见骨架 Holdout 上评估。

---

## 11. 评价指标

🟢 回归（R² / RMSE / MAE）与分类（准确率 / 加权 F1）：

$$
R^{2}=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2},\quad
\text{RMSE}=\sqrt{\tfrac1n\sum_i(y_i-\hat y_i)^2},\quad
\text{MAE}=\tfrac1n\sum_i|y_i-\hat y_i|
$$

$$
\text{Acc}=\tfrac1n\sum_i\mathbb{1}[\hat y_i=y_i],\qquad
F_1=2\,\frac{PR}{P+R},\qquad
F_1^{\text{weighted}}=\sum_c\frac{n_c}{N}F_1^{(c)}
$$

🔵 **ROC-AUC**（仅 CLI 脚本）：$\text{AUC}=P\big(s(\mathbf{x}^{+})>s(\mathbf{x}^{-})\big)$。不平衡数据集应使用它（或 PR-AUC）而不是准确率。

---

## 12. 4D 骨架跃迁虚拟筛选

🔵 **Tanimoto 系数**（ECFP4；Rogers & Hahn, 2010）

$$
T(A,B)=\frac{|A\cap B|}{|A\cup B|}=\frac{c}{a+b-c}
$$

🟢 **筛选判据**（`examples/scaffold_hopping_screen.py` 默认阈值）

$$
\text{Hit}=\Big\{\,x:\ \cos(\mathbf{z}_q,\mathbf{z}_x)\ge0.70\ \wedge\ T_{\text{ECFP4}}(q,x)\le0.35\Big\}
$$

🔵 **大库流式编码**：`ZAOTransformer.stream()` + `numpy.memmap`，编码期间内存只与分块大小有关：$O(\text{chunk\_size}\times2048)\ll O(N\times2048)$。

---

## 13. EGMOF 条件扩散与 WMSE

`egmof-rs` 的三段式结构（由模型文件名可见）：`prop2desc_unet`（目标性质 → 描述符，扩散 UNet）→ `desc2mof`（描述符 → MOF 序列，Beam 解码，宽度即 `topk`）→ `mof2desc_encoder`（回编码校验）。序列形如 `pcu+N101+E1`，即「拓扑 + 金属节点 + 连接边」。

🔵 **前向加噪、闭式解与训练目标**（标准 DDPM，ε-预测；Ho et al., 2020）

$$
q(\mathbf{x}_t\mid\mathbf{x}_{t-1})=\mathcal{N}\big(\mathbf{x}_t;\sqrt{1-\beta_t}\,\mathbf{x}_{t-1},\ \beta_t\mathbf{I}\big),\qquad
\mathbf{x}_t=\sqrt{\bar\alpha_t}\,\mathbf{x}_0+\sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon,\quad \bar\alpha_t=\prod_{s=1}^{t}(1-\beta_s)
$$

$$
\mathcal{L}=\mathbb{E}_{\mathbf{x}_0,\boldsymbol\epsilon,t}\Big[\big\|\boldsymbol\epsilon-\boldsymbol\epsilon_\theta(\mathbf{x}_t,t,c)\big\|^{2}\Big]
$$

条件 $c$ 就是界面上的「目标性质」。EGMOF 的具体参数化以其源码为准。

🔵 **DDIM 采样**（界面默认，确定性；Song et al., 2021）

$$
\mathbf{x}_{t-1}=\sqrt{\bar\alpha_{t-1}}\Big(\frac{\mathbf{x}_t-\sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon_\theta}{\sqrt{\bar\alpha_t}}\Big)+\sqrt{1-\bar\alpha_{t-1}}\,\boldsymbol\epsilon_\theta
$$

DDIM 通常能在远少于 1000 步的条件下得到相近质量，所以默认 `sampler=ddim, steps=50`；DDPM 更慢但样本更多样。

🟠 **WMSE 自洽性判据（示意）**

$$
\text{WMSE}=\frac{\sum_i w_i\,(d_i-\hat d_i)^{2}}{\sum_i w_i}
$$

按管线结构推断：$d_i$ 为扩散生成的目标描述符，$\hat d_i$ 为解码出的 MOF 经 `mof2desc` 回编码得到的描述符。**权重 $w_i$ 的具体定义以 EGMOF 源码为准。**`wmse_target`（默认 0.5）是通过阈值。

> ⚠️ WMSE 低 ≠ 实验上可合成。它只衡量生成管线内部自洽；真实筛选还需 `.cif` 组装、几何优化乃至 DFT 与合成可行性评估。

---

## 14. `[Lr]` 封端化学与置信度

EGMOF 用虚原子 `[Lr]`（铹，Z = 103）标记配体与金属簇的连接点，ZAO 需要闭合的有机分子，所以必须先封端。

🟢 **`auto` 模式规则**（`app/egmof_bridge.py · cap_lr_smiles()`）

$$
\text{cap}([\text{Lr}]-A)=\begin{cases}-\text{COOH} & A=\text{C}\\ -\text{H} & A\in\{\text{N},\text{O},\text{S}\}\end{cases}
$$

依据 PORMAKE 的组装约定：对羧酸根金属节点，羧基的碳与两个氧**属于金属节点**，所以配体碳上的连接点确实对应一个 −COOH。另有 `cooh` / `h` / `ch3` 三种统一模式。

🟢 **PORMAKE 连接点几何**：$r_X\approx0.75\ \text{Å}\approx\tfrac12 r_{\text{bond}}$——连接点放在距所属原子约半个键长处，组装时两个 X 重合并各自删除，拼出一根完整的键。

| `cap_confidence` | 含义 | 界面徽章 |
| :--- | :--- | :--- |
| `high` | 至少一个母体 MOF 只用羧酸根金属节点，−COOH 就是真实前驱体 | 封端可信 |
| `low` | 所有母体 MOF 的金属节点都不是纯羧酸根，−COOH 只是近似 | 封端近似 |
| `unknown` | 节点连接方式未知（如旧版目录） | 节点未知 |
| `null` | 未加 −COOH（全 −H，或强制 `h` / `ch3`） | — |

内置目录的 534 个金属节点里只有约 297 个是纯羧酸根连接，详见 [EGMOF 联合集成指南 §3.1](guides/EGMOF_INTEGRATION.md)。**能通过 RDKit 价键校验，不等于就是真实的配体前驱体。**

---

## 15. 显存、精度与批大小

🟢 **权重显存**：$M_{\text{weights}}=P\times b$，FP32 约 $222{,}692{,}486\times4\approx890$ MB，BF16 约 445 MB。**激活显存随 $B\times K$ 线性增长**——输入张量形状是 $(B\cdot K,100,\cdot)$，所以 `batch_size=16` 一次要处理 160 张构象图。

🟢 **精度选择**

$$
\text{dtype}=\begin{cases}\text{BF16} & \text{CC}\ge8.0\ \text{（Ampere 及更新架构）}\\ \text{FP32} & \text{CC}<8.0\ \text{（如 RTX 2080，CC 7.5）}\end{cases}
$$

BF16 需要原生硬件支持，更老的卡回退 FP32。这只影响速度与显存，**不影响表征的正确性**。默认 `batch_size=16` / `chunk_size=500`（Windows）/ `200`（WSL2）/ `n_jobs=4` 是 8 GB 显存卡的安全区。

---

## 16. 参考文献

1. Halgren, T. A. Merck molecular force field. I–V. *J. Comput. Chem.* 17, 490–641 (1996).
2. Riniker, S. & Landrum, G. A. Better informed distance geometry. *J. Chem. Inf. Model.* 55, 2562 (2015)；Wang, S., Witek, J., Landrum, G. A. & Riniker, S. *J. Chem. Inf. Model.* 60, 2044 (2020)（ETKDGv3）。
3. Satorras, V. G., Hoogeboom, E. & Welling, M. E(n) equivariant graph neural networks. *ICML* (2021).
4. Xu, K., Hu, W., Leskovec, J. & Jegelka, S. How powerful are graph neural networks? *ICLR* (2019).
5. Hendrycks, D. & Gimpel, K. Gaussian error linear units (GELUs). arXiv:1606.08415 (2016).
6. Bemis, G. W. & Murcko, M. A. The properties of known drugs. 1. Molecular frameworks. *J. Med. Chem.* 39, 2887 (1996).
7. Rogers, D. & Hahn, M. Extended-connectivity fingerprints. *J. Chem. Inf. Model.* 50, 742 (2010).
8. Ke, G. et al. LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS* (2017).
9. Akiba, T. et al. Optuna: a next-generation hyperparameter optimization framework. *KDD* (2019)；Bergstra, J. et al. Algorithms for hyper-parameter optimization. *NeurIPS* (2011)（TPE）。
10. Ho, J., Jain, A. & Abbeel, P. Denoising diffusion probabilistic models. *NeurIPS* (2020)；Song, J., Meng, C. & Ermon, S. Denoising diffusion implicit models. *ICLR* (2021).
11. Krenn, M. et al. Self-referencing embedded strings (SELFIES). *Mach. Learn.: Sci. Technol.* 1, 045024 (2020).
12. ZAO 模型权重与代码：[huggingface.co/syntheticgestalt/zao](https://huggingface.co/syntheticgestalt/zao)（SG-TVAR-1.0 协议）。
