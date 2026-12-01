## 这个 PR 解决了什么？

<!-- 一句话说明问题；如果是 Issue 修复，写上 Closes #编号 -->

## 改动内容

<!-- 按文件 / 模块列出，说明为什么这样改 -->

-

## 影响范围

- [ ] 前端 `app/static/`
- [ ] 后端 `app/server.py` 或 `app/wsl_worker.py`
- [ ] 文档（README 中英双语 / docs / examples）
- [ ] 测试 / CI
- [ ] 启动器 / 安装流程

平台影响（勾选并说明验证方式）：
- [ ] Windows 本机引擎（CUDA）
- [ ] Windows WSL2 全 GPU 引擎
- [ ] macOS Apple Silicon（MPS）
- [ ] macOS Intel（CPU）
- [ ] Linux（CPU / CUDA）

## 本地验证

四道零依赖门禁（CI 也会跑）：

```bash
python -m compileall -q app examples scripts tests smoke_test.py launch_zao_ui.pyw launch_zao_ui_mac.py
python -m unittest discover -s tests -v
python scripts/check_docs_links.py
python scripts/doctor.py --json
```

- [ ] 以上四道全部通过
- [ ] 需要真实环境的 `python smoke_test.py` 已运行，或说明无法运行的原因
- [ ] 贴出关键输出（设备、耗时、shape / 测试条数）

## 未完成 / 已知限制

<!-- 诚实写下没验证的部分，比「全部完成」更有价值 -->

## 检查清单

- [ ] 用户可见变化已同步 `README.md` 与 `README.en.md`
- [ ] 新增或修改的 API 已同步 `docs/API_REFERENCE.md`
- [ ] 版本变化已写入 `CHANGELOG.md` 的 Unreleased
- [ ] 未提交 `outputs/`、`models/`、权重、`.npy`、`.joblib` 等运行时产物

详见 `CONTRIBUTING.md`。
