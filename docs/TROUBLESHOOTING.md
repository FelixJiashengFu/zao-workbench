# 故障排查手册 · Troubleshooting

按「症状 → 原因 → 处理」组织。**先跑体检**，把输出贴进 Issue 可以省掉大半来回：

```bash
python scripts/doctor.py             # 人类可读
python scripts/doctor.py --json      # 便于附到 Issue / CI
python scripts/doctor.py --strict    # 缺依赖时返回非零退出码
```

服务还活着时，另两个探针很有用：

```bash
curl -s http://127.0.0.1:8765/api/health
curl -s "http://127.0.0.1:8765/api/system?refresh_wsl=true"
```

---

## 1. 安装与环境

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'zao'` | `requirements.txt` 只包含工作台直接依赖，`zao` 与 `torch` 需按平台单独安装 | 按 [README § 快速安装](../README.md#快速安装与使用) 执行 `uv pip install ... torch zao` 后再装 `requirements.txt` |
| `import torch` 成功但 `torch.cuda.is_available()` 为 `False` | 装成了 CPU 版 torch，或驱动 / CUDA 运行时不匹配 | Windows 用 `uv pip install --torch-backend=cu128 torch zao`；核对 `nvidia-smi` 与 `torch.version.cuda` |
| macOS 上 `uv pip install` 报 wheel `RECORD` 校验失败 | 项目放在 exFAT 外接盘，macOS 生成 `._numba` 等 AppleDouble 文件 | 换 APFS 卷，或在新 venv 里用 `pip install --no-compile torch -r requirements.txt`（见 [README.en.md](../README.en.md#macos-installation--launch)） |
| Apple Silicon 上 Murcko 骨架提取报错 | RDKit 2026.9.2 / 2026.9.3 的 macOS arm64 wheel 回归 | `requirements.txt` 已把该平台固定为 `rdkit==2026.9.1`，勿手动升级（[rdkit#9836](https://github.com/rdkit/rdkit/issues/9836)） |
| 首次编码卡在下载权重 / 报 401 | 未同意 `SG-TVAR-1.0` 协议或未登录 | 在 Hugging Face 模型页接受协议 → `hf auth login`；用 `doctor.py` 检查缓存路径 |

---

## 2. 启动与界面

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| `Address already in use: 8765` | 上次服务未退出，或别的程序占用端口 | 用 `POST /api/shutdown` 正常关闭；或结束占用 8765 的 Python 进程；`doctor.py` 会报告端口状态 |
| 双击快捷方式没反应 / 窗口一闪而过 | 启动器找不到 venv、或后端起不来 | 在仓库根目录手动跑 `python -m uvicorn app.server:app --host 127.0.0.1 --port 8765` 看完整栈；Windows 用 `.venv\Scripts\python.exe` |
| macOS 提示「无法打开，因为来自身份不明的开发者」 | Gatekeeper 拦截 `.command` | 系统设置 → 隐私与安全性 → 仍要打开；或直接用终端命令启动 |
| 前端能开但接口 404 / 静态资源 404 | 从错误的工作目录启动，或把 `index.html` 单独拷走 | 必须在仓库根目录启动；`app/static/` 与 `zao.ico` 由后端挂载，见 [DEVELOPMENT.md](DEVELOPMENT.md) |
| 接口返回 403「已拒绝非本机请求」 | 用局域网 IP / 自定义域名访问，或请求来自其他网站（`app/local_guard.py` 的 DNS rebinding / CSRF 防护） | 用 `http://127.0.0.1:8765/` 打开；确需远程访问时设置 `ZAO_ALLOWED_HOSTS=<主机名或 IP>` 再启动，详见 [API_REFERENCE.md](API_REFERENCE.md) |
| EGMOF 生成 / CIF 组装一直不结束 | 子进程卡住（例如 xtb 不收敛） | 点「取消」，或调大/调小面板上的「超时 (s)」；超时后整个子进程树会被强制终止 |
| 「原理与公式」页的公式显示成纯文字或排版错乱 | 浏览器 / WebView 过旧，不支持 MathML Core（公式离线渲染，不依赖任何 CDN） | 使用 Chrome / Edge 109 及以上（2023-01 起原生支持），Firefox / Safari 也可；先更新系统浏览器 |
| 暗色主题没生效，或想固定成亮色 | 主题默认跟随系统，选择保存在浏览器 `localStorage`（键 `zao-theme`） | 点顶栏主题开关；或加 `?theme=light` / `?theme=dark` 临时覆盖；清除站点数据可恢复「跟随系统」 |
| 顶栏显示 NVIDIA / CUDA 信息不对 | 旧版本在非 Windows 平台误报 | 该问题已在 PR #2 修复；升级到 `main` 最新提交，并用 `/api/system` 核对 `apple_mps` 字段 |

---

## 3. 编码与显存

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| `CUDA out of memory` | `batch_size` / `num_conformers` 过大，或本机模型与 WSL2 引擎同时驻留 | 先点顶栏 **释放显存**（`POST /api/unload`），再把 `batch_size` 降到 8、`num_conformers` 降到 5；大库改用 `examples/stream_encode_library.py` 的流式路径 |
| WSL2 引擎一直显示「不可用」 | WSL2 Ubuntu 未安装、`nvmolkit` 未装、`nvidia-smi -L` 在 WSL 内失败，或探测缓存是旧的 | 在 WSL2 内逐项验证；用 `/api/system?refresh_wsl=true` 强制重探；命令细节见 [README § WSL2](../README.md#3-安装-wsl2-全-gpu-后端可选适合大批量构象加速) |
| 切换到 WSL2 后本机显存没释放 | 互斥逻辑依赖 `unload_windows_model()` | 手动调 `POST /api/unload`，返回 `was_loaded` 与最新 `gpu` 状态；若仍占用，重启服务 |
| 编码任务卡在 `running` 不动 | 后台线程异常或 WSL worker 无响应 | 轮询 `/api/jobs/{job_id}` 看 `logs` 与 `error`；`logs/` 目录保留运行记录；必要时关服务重启 |
| `AssertionError: Unexpected shape` / 出现 NaN | 模型权重损坏或输入分子超出适用域 | 先看 [README § 能力边界](../README.md#能力边界与使用限制)：分子量 100–1000 Da、含氢原子数 ≤ 100、需 MMFF94 参数；先跑 `examples/preflight_check.py` 做数据体检 |

---

## 4. 数据、训练与预测

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| CSV 导入后 SMILES 列选错 | 表头不是 `smiles` / `smi` / `canonical_smiles` / `mol`，解析回退到第一列 | 改表头或在导入界面手动指定；`.smi` 用「SMILES + 可选名称」两列格式，见 [API §5](API_REFERENCE.md#5-上传与下载细节) |
| 中文/乱码表头 | 编码非 UTF-8 | 解析用 `utf-8-sig`；把文件另存为 UTF-8（带 BOM 也可） |
| 骨架划分报「独特骨架数少于折数」 | 数据集骨架太单一，`GroupKFold` 无法分组 | 减小 `n_splits` 或改用 `shuffle` 模式；这正是防泄漏检查在提醒你数据不够多样 |
| 模型 R² 很差、甚至为负 | 24 分子 ESOL 只是 9 秒教学示例，无法泛化 | 用 ≥ 200–1000 化合物、`--n-trials 50..100`，并报告内折 CV 与 Holdout 全部指标，见 [实验指南](guides/EXPERIMENT_GUIDE.md) |
| 预测时找不到模型 | `model_name` 与 `models/` 里的文件名不一致 | 用 `/api/system` 的 `models` 列表核对；`models/` 默认被 `.gitignore` 忽略，换机器需自行拷贝 |

---

## 5. 自检、测试与 CI

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| `python smoke_test.py` 报 `--device cuda requested ... is False` | 显式指定了本机没有的后端 | 用默认 `auto`（CUDA → MPS → CPU）或 `--device cpu` |
| `python smoke_test.py` 在 macOS 上导入 `nvMolKit` 失败 | Windows 专属可选后端不存在 | 新版自检只报告 `unavailable`，不会中断；升级到含跨平台自检的提交 |
| CI 红在 `check_docs_links.py` | 文档里的相对链接指向不存在的文件 | 本地跑 `python scripts/check_docs_links.py`，它会列出文件与行号 |
| `unittest` 在 CI 报缺少 torch / zao | 测试误引入了重型依赖 | `tests/` 必须保持零第三方依赖，用 stub 注入，见 [CONTRIBUTING.md](../CONTRIBUTING.md#3-测试要求) |
| macOS arm64 工作流排队很久、甚至 `cancelled` 且没有任何步骤日志 | GitHub 托管 Apple Silicon runner 池容量不足，job 排队约 15 分钟未拿到机器就被取消（常伴 `The job was not acquired by Runner of type hosted`） | 不是仓库代码问题，**重跑该工作流即可**。PR CI 已移到 Ubuntu + Windows，不受影响；急需验证时在 Actions 页手动触发 `macos-arm64.yml` |
| `real-smoke` job 显示跳过、日志有 `HF_TOKEN secret is not set` | 仓库未配置 Hugging Face token | 在 Settings → Secrets and variables → Actions 添加 `HF_TOKEN`；token 所属账号须先在 [Hugging Face 模型页](https://huggingface.co/syntheticgestalt/zao) 接受 `SG-TVAR-1.0` 协议 |
| 真实冒烟报 401 / `gated repo` | 权重是受协议保护的私有下载，裸请求返回 401；或 token 账号未接受协议、token 无 `read` 权限 | 换用已接受协议的账号生成的 read token；更新 `HF_TOKEN` 后重跑 |
| `real-smoke` 在 MPS 上报算子未实现 / 设备错误 | 个别 PyTorch 算子缺少 MPS kernel，`zao` 官方参数表也未正式列出 `mps` | 工作流已设 `PYTORCH_ENABLE_MPS_FALLBACK=1`；仍失败时手动触发并把 `device` 设为 `cpu` 复跑，若 CPU 通过即可判定是 MPS 环境问题而非代码回归 |

---

## 6. 仍然没解决？

请按 [Bug Report 模板](../.github/ISSUE_TEMPLATE/bug_report.md) 提交，附上：

1. `python scripts/doctor.py --json` 输出（可删去敏感路径）；
2. 平台、Python / PyTorch / ZAO / RDKit 版本；
3. 完整报错栈与 `/api/jobs/{job_id}` 的 `logs` / `error`；
4. 复现步骤与最小 SMILES / CSV 样例。
