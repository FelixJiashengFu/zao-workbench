# 开发者手册 · Development Guide

面向想改工作台代码的人。读完这份文档，你应该能回答：一个分子从 SMILES 到 2,048 维向量再到预测值，经过哪些文件；新增一个 API 要改哪几处；发布前要跑哪些检查。

---

## 1. 目录地图

```
zao-workbench/
├── app/
│   ├── server.py          # FastAPI 后端：路由、任务调度、RDKit 校验、训练/预测
│   ├── similarity.py      # 表征库发现、余弦检索、k-means++、MaxMin（模块级仅标准库，numpy 懒加载）
│   ├── jobqueue.py        # FifoJobLock：先进先出的单任务锁，供 /api/queue 内省
│   ├── history.py         # jobs/history/ 下的运行历史读写（仅标准库）
│   ├── wsl_worker.py      # WSL2 Ubuntu 侧 GPU worker（读写 jobs/ 下 JSON）
│   ├── make_icon.py       # 生成 zao.ico
│   ├── zao.ico
│   └── static/            # 零构建前端：index.html / app.js / styles.css / glass.css / i18n.js / theory.js / theory_en.js / theme.js
│       ├── glass.css      # 页间同款玻璃界面：两套主题的设计变量与组件样式（在 styles.css 之后加载）
│       ├── i18n.js        # 离线中英双语词典、DOM 翻译与动态文案切换（zao-lang / ?lang=zh|en）
│       ├── theory.js      # 「原理与公式」页：章节数据、MathML 公式、来源徽章、玻尔兹曼演示
│       ├── theory_en.js   # 「原理与公式」英文版 17 节数据与 MathML 公式
│       └── theme.js       # 亮 / 暗色主题（在 <head> 同步执行，避免闪烁）
├── docs/
│   ├── API_REFERENCE.md       # 33 个端点与请求模型
│   ├── DEVELOPMENT.md         # 本文
│   ├── THEORY.md              # 原理与公式（应用内「原理与公式」页的 Markdown 孪生版）
│   ├── TROUBLESHOOTING.md     # 按症状排查
│   ├── guides/                # 中英双语实验实战指南
│   ├── architecture/          # 离线可用的 2D / 3D 交互式架构图
│   └── screenshots/           # README 截图与 GIF
├── .github/workflows/         # ci.yml（PR 快车道）/ macos-arm64.yml（定时 + 手动）
├── examples/                  # 4 个进阶 CLI 脚本 + 3 个教学数据集
├── scripts/
│   ├── create_shortcut.ps1 / create_shortcut_mac.sh
│   ├── doctor.py              # 零依赖环境体检
│   └── check_docs_links.py    # 零依赖 Markdown 相对链接检查
├── tests/                     # 零第三方依赖 unittest 套件（test_theory_panel.py 与 test_i18n.py 另需 node，缺失则跳过）
├── smoke_test.py              # 需真实依赖的端到端编码自检
├── launch_zao_ui.pyw          # Windows 无黑框启动器
├── launch_zao_ui_mac.py       # macOS 启动器
├── requirements.txt
├── CONTRIBUTING.md / CHANGELOG.md / CITATION.cff
└── README.md / README.en.md
```

运行时生成、且被 `.gitignore` 忽略的目录：`outputs/`（编码 CSV/NPY、划分结果、预测结果）、`models/`（`.joblib` 模型）、`jobs/`（WSL 任务交换文件）、`logs/`、`outputs/` 之外的特征缓存 `.zao_feature_cache/`、`outputs` 同级的 `.zao_cache/`。

---

## 2. 数据流（一次编码）

```
SMILES (前端 / CSV / 预设)
   │  POST /api/inspect → RDKit 2D SVG + MW / H 数 / MMFF94 校验
   ▼
POST /api/encode → 创建 job_id（queued）
   │
   ├─ engine="windows" → app/server.py 后台线程
   │      get_windows_transformer() → ZAOTransformer(device=_pick_local_device())
   │      conformer_backend="cpu" → 10 构象 → 2,048 维 .npy/.csv
   │
   └─ engine="wsl2"（仅 Windows）→ unload_windows_model() 释放本机显存
          → run_wsl_job() 写 jobs/<id>/request.json
          → app/wsl_worker.py 在 WSL2 venv 中调用 nvMolKit 全 GPU 构象
          → 写回 result.json，后端读回并汇总
   ▼
余弦相似度矩阵 + 2D PCA → 前端 app.js 绘图
   ▼
GET /api/jobs/<id> 轮询：queued → running → done | error
```

三个关键设计约定：

1. **设备优先级统一**：CUDA → Apple MPS → CPU，见 `server.py::_pick_local_device()`；CLI 自检的等价实现在 `smoke_test.py::pick_device()`。
2. **显存互斥**：切到 WSL2 引擎前先卸载本机模型缓存并 `torch.cuda.empty_cache()`；macOS 走 `torch.mps.empty_cache()`。
3. **长任务异步**：所有重计算都在后台线程，HTTP 只返回 `job_id`；异常写入 job 的 `error`，不要让请求直接 500。

---

## 3. 本地开发循环

```bash
# 1) 环境体检（无需 zao）
python scripts/doctor.py

# 2) 启动后端（需按 README 安装完整依赖）
python -m uvicorn app.server:app --host 127.0.0.1 --port 8765 --reload

# 3) 改动后跑四道零依赖门禁
python -m compileall -q app examples scripts tests smoke_test.py launch_zao_ui.pyw launch_zao_ui_mac.py
python -m unittest discover -s tests -v
python scripts/check_docs_links.py
python scripts/doctor.py --json

# 4) 有完整环境时再跑真实编码
python smoke_test.py
```

`--reload` 便于开发；注意它会重启进程并清空内存中的 job 字典，长任务调试时建议关掉。

---

## 4. 新增一个 API 端点的步骤

1. 在 `app/server.py` 的请求模型区加 `BaseModel`（字段带 `Field(...)` 约束）。
2. 写路由函数；纯计算直接返回，超过 1 秒的任务走 `_jobs` + 后台线程（照抄 `start_encode` 的结构）。
3. 在 `app/static/app.js` 加前端调用与状态展示；`index.html` 加控件；`styles.css` 补样式。
4. 更新 [API_REFERENCE.md](API_REFERENCE.md) 的端点表、请求字段表与错误码。
5. 用户可见变化同步 `README.md` + `README.en.md`，并在 [CHANGELOG.md](../CHANGELOG.md) 的 `Unreleased` 记一笔。
6. 涉及平台差异时，在 PR 描述里写明 Windows / macOS / Linux 三条路径各自的验证方式。

---

## 5. 前端约定

- 无构建步骤：原生 HTML + CSS + JavaScript，不引入 npm / CDN；`app/static/` 由 FastAPI 的 `StaticFiles` 挂载。
- 非 Windows 平台隐藏 WSL2 相关控件（依据 `/api/system` 返回），标签使用平台中性措辞。
- 轮询间隔 0.5–1 s；`status` 为 `done` / `error` 立即停止并渲染结果或错误。
- 截图与架构图放 `docs/`，架构图 HTML 必须离线双击可用。
- 「原理与公式」页的全部内容在 `app/static/theory.js` 的 `SECTIONS` 数组里；每个公式用 `eq(标题, 公式, 说明, 徽章)` 声明，徽章必须是 `impl`（与代码一致）/ `std`（标准形式）/ `est`（依架构图整理）之一——**只有能在本仓库源码中逐项核对的才可标 `impl`**。「源码定位」里写的 `文件 · 函数()` 必须真实存在（测试会检查）。改了 `theory.js` 请同步 `docs/THEORY.md`。
- MathML 注意事项：不要用 `mathvariant` 的 bold / script（MathML Core 不支持，改用 Unicode 数学字母，如 𝐡 𝒞 ℝ）；不留空 token；`msub` / `msup` 恰好两个子元素；一元负号要单独放进 `<mrow>`，否则会按二元运算符加间距。
- 主题：`theme.js` 只负责设置 `data-theme`；暗色全部靠 `styles.css` 里 `[data-theme="dark"]` 的变量覆盖，新增颜色请用 CSS 变量，不要硬编码。

---

## 6. 测试与 CI 分层

| 层 | 位置 | 依赖 | 目的 |
| --- | --- | --- | --- |
| 语法编译 | CI `compileall` | 无 | 拦住低级语法错误 |
| 单元测试 | `tests/` + `unittest` | 仅标准库 | 设备选择、体检逻辑、链接检查、依赖 pin 与 workflow 回归护栏；`test_theory_panel.py` 用 `node` 校验原理页 MathML 与源码引用（无 `node` 自动跳过） |
| 文档检查 | `scripts/check_docs_links.py` | 仅标准库 | 拦住坏掉的相对链接 |
| 环境体检 | `scripts/doctor.py --json` | 仅标准库 | 报告依赖 / 权重 / 端口状态 |
| API 集成 | `tests/test_library_api.py` | fastapi + httpx + rdkit + numpy（缺失自动跳过） | 用 torch / zao 替身跑真实路由：建库、检索、聚类、历史、队列 |
| 端到端冒烟 | `smoke_test.py` | torch + zao + RDKit + 权重 | 真实编码出 `(3, 2048)` 有限向量 |

前四层在两条流水线上跑，第五层挂在 arm64 工作流的可选 job 里：

| 工作流 / Job | 触发 | Runner | 用途 |
| --- | --- | --- | --- |
| [`ci.yml`](../.github/workflows/ci.yml) | `push` 到 main / 任意 PR / 手动 | `ubuntu-latest`、`windows-latest` | PR 快车道，稳定且秒级完成 |
| [`macos-arm64.yml`](../.github/workflows/macos-arm64.yml) · `arm64-checks` | 每周一 03:17 UTC 定时 / `workflow_dispatch` | `macos-latest`（Apple Silicon） | 零依赖四道门禁 + `platform.machine() == arm64` 断言 |
| [`macos-arm64.yml`](../.github/workflows/macos-arm64.yml) · `real-smoke` | 同上；手动触发可用 `run_real_smoke=false` 关闭 | `macos-latest`（Apple Silicon） | 安装 torch / zao / RDKit，下载权重，跑真实 MPS 编码 |

> 为什么拆开：GitHub 托管的 macOS arm64 runner 池容量紧张，job 可能排队约 15 分钟后被取消且没有任何步骤日志，这属于平台供给问题。把 OS 无关的零依赖门禁留在 PR、把 arm64 放到定时/手动，既不放弃 Apple Silicon 验证，也不让 PR 莫名变红。

第五层（`real-smoke`）的前置条件：

1. 仓库 secret **`HF_TOKEN`**（Settings → Secrets and variables → Actions），token 所属账号必须已在 [Hugging Face](https://huggingface.co/syntheticgestalt/zao) 接受 `SG-TVAR-1.0` 协议——裸下载会返回 401。
2. 权重约 890 MB，首次下载后由 `actions/cache@v6` 缓存到 `~/.cache/huggingface/hub`，后续命中缓存。
3. 未配置 secret 时，job 在第一步就打印 skip 提示并成功结束，**不会**安装 torch 或消耗 macOS 分钟数下载模型。
4. 手动触发可指定 `device`（`auto` / `mps` / `cpu`）定位问题；`auto` 在 Apple Silicon 上选 MPS，并设置 `PYTORCH_ENABLE_MPS_FALLBACK=1` 以容忍个别缺少 MPS kernel 的算子。

> `zao` 的 `ZAOTransformer` 把 `device` 字符串直接交给 `torch.device()`，官方参数表只列了 `auto` / `cuda` / `cpu`，但 `mps` 在 PyTorch 侧是合法设备；若 MPS 路径报错，先用 `device=cpu` 复跑以区分「环境问题」与「代码问题」。

---

## 7. 发布检查清单

- [ ] `CHANGELOG.md` 的 `Unreleased` 归入新版本，日期与版本号符合 SemVer。
- [ ] 中英 README 的安装命令、截图与链接全部核对；`python scripts/check_docs_links.py` 通过。
- [ ] PR CI（Ubuntu / Windows）全绿，`macos-arm64.yml` 最近一次定时或手动运行全绿；若 `HF_TOKEN` 已配置，确认 `real-smoke` 真实跑出 `(3, 2048)` 而非 skip。
- [ ] 确认 `outputs/`、`models/`、权重、`.npy`、`.joblib` 未被提交（`git status --ignored` 抽查）。
- [ ] 打 tag、写 Release Notes，注明对应的 `zao` 版本与权重协议要求。
- [ ] 同步 `CITATION.cff` 的 `version` / `date-released`；Release Notes 取自 `CHANGELOG.md` 对应小节，用 `gh release create vX.Y.Z --notes-file …` 发布。
- [ ] 若改动了启动器，Windows `.lnk` 与 macOS `.command` 两条路径各实测一次。

---

## 8. 相关文档

- [CONTRIBUTING.md](../CONTRIBUTING.md) — 分支、提交、PR 清单
- [API_REFERENCE.md](API_REFERENCE.md) — 端点与请求模型
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — 故障排查
- [guides/EXPERIMENT_GUIDE.md](guides/EXPERIMENT_GUIDE.md) — 6 条科研实验路线
- [examples/README.md](../examples/README.md) — 进阶脚本速查
- [THEORY.md](THEORY.md) — 原理与公式（应用内「原理与公式」页的 Markdown 版）
