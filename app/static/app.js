(() => {
  const state = {
    engine: "windows",
    presets: null,
    encodeCsvData: null,
    trainCsvData: null,
    trainDataset: null, // { smiles, y, names }
    inspectTimer: null,
    systemTimer: null,
    egmofStatus: null,
    egmofMofs: [],
    egmofExtracted: null,
    egmofMofCsvName: null,
  };

  const $ = (id) => document.getElementById(id);
  const APPLE_MPS_LABEL = "Apple GPU (MPS) 可用";

  function showToast(msg, type = "success") {
    const el = $("global-toast");
    el.textContent = msg;
    el.className = `toast ${type}`;
    el.classList.remove("hidden");
    clearTimeout(el._hideTimer);
    el._hideTimer = setTimeout(() => el.classList.add("hidden"), 5000);
  }

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function parseSmilesLines(text) {
    const smiles = [];
    const names = [];
    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line || line.startsWith("#")) continue;
      if (line.includes(",")) {
        const idx = line.indexOf(",");
        const left = line.slice(0, idx).trim();
        const right = line.slice(idx + 1).trim();
        if (left && right) {
          names.push(left);
          smiles.push(right);
        }
      } else if (/\s+/.test(line)) {
        const parts = line.split(/\s+/);
        smiles.push(parts[0]);
        names.push(parts.slice(1).join(" ") || `Mol_${smiles.length}`);
      } else {
        smiles.push(line);
        names.push(`Mol_${smiles.length}`);
      }
    }
    return { smiles, names };
  }

  async function apiJson(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  // ---------------------------------------------------------------------------
  // Navigation & Engine Switcher
  // ---------------------------------------------------------------------------

  function activateTab(tabBtnId) {
    const btn = $(tabBtnId);
    if (!btn) return;
    document.querySelectorAll(".nav-item").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    $(btn.getAttribute("aria-controls")).classList.add("active");
  }

  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(btn.id));
  });

  function setEngine(eng) {
    state.engine = eng;
    $("eng-btn-windows").classList.toggle("active", eng === "windows");
    $("eng-btn-wsl2").classList.toggle("active", eng === "wsl2");
    $("enc-chunk").value = eng === "wsl2" ? "200" : "500";
  }

  function engineLabel(engine) {
    return engine === "windows" ? "本机引擎" : engine;
  }

  $("eng-btn-windows").addEventListener("click", () => setEngine("windows"));
  $("eng-btn-wsl2").addEventListener("click", () => setEngine("wsl2"));

  // ---------------------------------------------------------------------------
  // System Telemetry & Files
  // ---------------------------------------------------------------------------

  async function refreshSystem(refreshWsl = false) {
    try {
      const data = await apiJson(`/api/system?refresh_wsl=${refreshWsl ? "true" : "false"}`);
      $("zao-version-pill").textContent = `v${data.windows.zao}`;

      if (data.gpu?.apple_mps === true) {
        $("pill-vram").textContent = APPLE_MPS_LABEL;
      } else if (data.gpu?.available) {
        const usedGb = (data.gpu.vram_used_mib / 1024).toFixed(1);
        const totalGb = (data.gpu.vram_total_mib / 1024).toFixed(1);
        $("pill-vram").textContent = `${data.gpu.name} · ${usedGb} / ${totalGb} GB (${data.gpu.temp_c}°C)`;
      } else {
        $("pill-vram").textContent = "GPU: 未检测到";
      }

      if (data.ram) {
        $("pill-ram").textContent = `内存可用: ${data.ram.avail_gb} / ${data.ram.total_gb} GB`;
      }

      const wslOk = Boolean(data.wsl2 && data.wsl2.available);
      $("dot-wsl2").className = `dot ${wslOk ? "ok" : "warn"}`;
      $("eng-btn-wsl2").disabled = !wslOk;
      if (!wslOk && state.engine === "wsl2") {
        setEngine("windows");
      }

      renderSystemTab(data);
      renderModelsDropdown(data.models || []);
    } catch (err) {
      $("pill-vram").textContent = "服务未连接";
    }
  }

  function renderSystemTab(data) {
    let gpuStr = "未检测到";
    if (data.gpu?.apple_mps === true) {
      gpuStr = APPLE_MPS_LABEL;
    } else if (data.gpu?.available) {
      gpuStr = `${data.gpu.name} · ${data.gpu.vram_used_mib}/${data.gpu.vram_total_mib} MiB · 驱动 ${data.gpu.driver}`;
    }
    const wslStr = data.wsl2?.available
      ? `可用 (nvMolKit ${data.wsl2.nvmolkit}, ZAO ${data.wsl2.zao})`
      : `不可用 (${data.wsl2?.error || "未检测到环境"})`;
    const egStr = data.egmof?.binary_found
      ? `已就绪 (${data.egmof.models_ready ? "ONNX 模型齐全" : "缺少 ONNX 模型"})`
      : "未检测到 egmof-rs（可使用导入/示例提取模式）";

    $("system-cards-body").innerHTML = `
      <div class="sys-kv"><span>GPU 状态</span><span>${escapeHtml(gpuStr)}</span></div>
      <div class="sys-kv"><span>主机系统内存</span><span>可用 ${data.ram.avail_gb} GB / 共 ${data.ram.total_gb} GB (${data.ram.used_percent}%)</span></div>
      <div class="sys-kv"><span>本机引擎</span><span>torch ${escapeHtml(data.windows.torch)} · CUDA=${data.windows.cuda_available} · 模型已驻留=${data.windows.model_loaded ? "是" : "否"}</span></div>
      <div class="sys-kv"><span>WSL2 全 GPU 引擎</span><span>${escapeHtml(wslStr)}</span></div>
      <div class="sys-kv"><span>EGMOF Rust 引擎</span><span>${escapeHtml(egStr)}</span></div>
      <div class="sys-kv"><span>HF 权重本地缓存</span><span>${data.windows.weights_cached ? "已缓存 (model.safetensors)" : "首次编码时自动下载"}</span></div>
    `;

    const models = data.models || [];
    $("sys-models-tbody").innerHTML = models.length
      ? models
          .map((m) => {
            const metricTxt = Object.entries(m.metrics || {})
              .map(([k, v]) => `${k}=${v}`)
              .join(", ") || "-";
            return `<tr>
              <td><strong>${escapeHtml(m.name)}</strong></td>
              <td>${escapeHtml(m.task_type)}</td>
              <td><code>${escapeHtml(engineLabel(m.engine))}</code></td>
              <td class="mono-cell">${escapeHtml(metricTxt)}</td>
              <td><a class="btn btn-secondary btn-sm" href="/api/download/models/${encodeURIComponent(m.filename)}" download>下载</a></td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="5" class="muted-text">暂无已保存的模型</td></tr>`;

    const outputs = data.outputs || [];
    $("sys-outputs-tbody").innerHTML = outputs.length
      ? outputs
          .map(
            (f) => `<tr>
              <td class="mono-cell">${escapeHtml(f.name)}</td>
              <td>${f.size_kb} KB</td>
              <td>${escapeHtml(f.mtime)}</td>
              <td><a class="btn btn-secondary btn-sm" href="/api/download/outputs/${encodeURIComponent(f.name)}" download>下载</a></td>
            </tr>`
          )
          .join("")
      : `<tr><td colspan="4" class="muted-text">暂无输出文件</td></tr>`;
  }

  function renderModelsDropdown(models) {
    const sel = $("pred-model-select");
    const prev = sel.value;
    if (!models.length) {
      sel.innerHTML = `<option value="">暂无已保存模型，请先在左侧训练</option>`;
      return;
    }
    sel.innerHTML = models
      .map(
        (m) =>
          `<option value="${escapeHtml(m.name)}">${escapeHtml(m.name)} (${escapeHtml(m.task_type)} · ${escapeHtml(engineLabel(m.engine))})</option>`
      )
      .join("");
    if (models.some((m) => m.name === prev)) {
      sel.value = prev;
    }
  }

  $("btn-unload-vram").addEventListener("click", async () => {
    try {
      const res = await apiJson("/api/unload", { method: "POST" });
      showToast(res.was_loaded ? "已卸载本机模型" : "当前无驻留模型");
      refreshSystem();
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("btn-shutdown").addEventListener("click", async () => {
    if (!confirm("确定要关闭 ZAO 分子工作台后台服务吗？")) return;
    try {
      await apiJson("/api/shutdown", { method: "POST" });
      clearInterval(state.systemTimer);
      document.body.innerHTML = `
        <div style="display:flex;align-items:center;justify-content:center;height:100vh;background:#f6f8fa;font-family:'Segoe UI',sans-serif;">
          <div style="background:#fff;border:1px solid #dde3ea;border-radius:8px;padding:28px 36px;text-align:center;max-width:420px;">
            <h2 style="margin:0 0 8px;color:#111827;">服务已安全关闭</h2>
            <p style="margin:0;color:#556275;">再次使用时可双击桌面「ZAO 分子工作台」快捷方式启动。</p>
          </div>
        </div>`;
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("btn-open-outputs").addEventListener("click", () => apiJson("/api/open-folder", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ folder: "outputs" }) }));
  $("btn-open-outputs-dir").addEventListener("click", () => apiJson("/api/open-folder", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ folder: "outputs" }) }));
  $("btn-open-models-dir").addEventListener("click", () => apiJson("/api/open-folder", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ folder: "models" }) }));
  $("btn-refresh-system").addEventListener("click", () => refreshSystem(true));
  $("btn-refresh-models").addEventListener("click", () => refreshSystem(false));

  // ---------------------------------------------------------------------------
  // Polling helper
  // ---------------------------------------------------------------------------

  function pollJob(jobId, logEl, onDone, onError) {
    const timer = setInterval(async () => {
      try {
        const job = await apiJson(`/api/jobs/${jobId}`);
        if (logEl) {
          logEl.textContent = (job.logs || []).join("\n");
          logEl.scrollTop = logEl.scrollHeight;
        }
        if (job.status === "done") {
          clearInterval(timer);
          refreshSystem();
          onDone(job.result);
        } else if (job.status === "error") {
          clearInterval(timer);
          refreshSystem();
          onError(job.error || "任务执行失败");
        } else if (job.status === "cancelled") {
          clearInterval(timer);
          refreshSystem();
          onError(job.error || "任务已取消", { cancelled: true });
        }
      } catch (err) {
        clearInterval(timer);
        onError(err.message);
      }
    }, 600);
  }

  // ---------------------------------------------------------------------------
  // Tab 1: Encode & Explore
  // ---------------------------------------------------------------------------

  async function runInspect() {
    const { smiles, names } = parseSmilesLines($("encode-smiles-input").value);
    if (!smiles.length) {
      $("inspect-summary").textContent = "等待输入 SMILES…";
      $("inspect-grid").innerHTML = `<div class="empty-state">在上方输入 SMILES 或点击「载入示例」，将自动渲染 2D 结构并校验分子量 (100~1000 Da)、原子数 (≤100) 与 MMFF94 力场兼容性。</div>`;
      return;
    }
    try {
      const res = await apiJson("/api/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ smiles, names }),
      });
      const okCount = res.items.filter((x) => x.eligible).length;
      $("inspect-summary").textContent = `预览前 ${res.inspected} / 共 ${res.total_received} 个分子 · ${okCount} 个通过 ZAO 校验`;
      $("inspect-grid").innerHTML = res.items
        .map((item) => {
          const badgeCls = item.eligible ? "badge-ok" : "badge-err";
          const svgHtml = item.svg || `<span class="muted-text">无法绘制</span>`;
          const meta = item.mw !== null ? `MW ${item.mw} · ${item.atoms_with_h} 原子` : "无效 SMILES";
          return `
            <div class="mol-card">
              <div class="mol-svg-box">${svgHtml}</div>
              <div class="mol-title" title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</div>
              <div class="mol-meta">${escapeHtml(meta)}</div>
              <div><span class="badge ${badgeCls}">${escapeHtml(item.reason)}</span></div>
            </div>`;
        })
        .join("");
    } catch (err) {
      $("inspect-summary").textContent = `校验出错: ${err.message}`;
    }
  }

  $("encode-smiles-input").addEventListener("input", () => {
    clearTimeout(state.inspectTimer);
    state.inspectTimer = setTimeout(runInspect, 450);
  });

  $("btn-load-encode-preset").addEventListener("click", () => {
    if (!state.presets) return;
    const key = $("encode-preset-select").value;
    const preset = state.presets.encode_presets[key];
    if (!preset) return;
    $("encode-smiles-input").value = preset.items.map((x) => `${x.name},${x.smiles}`).join("\n");
    $("encode-csv-mapper").classList.add("hidden");
    runInspect();
  });

  $("encode-file-input").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const data = await apiJson("/api/parse-csv", { method: "POST", body: fd });
      state.encodeCsvData = data;
      $("encode-csv-info").textContent = `已读取 ${file.name} (${data.row_count} 行)`;
      $("encode-csv-smiles-col").innerHTML = data.columns.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
      $("encode-csv-smiles-col").value = data.smiles_col;
      const nameOpts = [`<option value="">(自动编号)</option>`].concat(
        data.columns.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`)
      );
      $("encode-csv-name-col").innerHTML = nameOpts.join("");
      const guessName = data.columns.find((c) => /name|id|compound|mol/i.test(c) && c !== data.smiles_col) || "";
      $("encode-csv-name-col").value = guessName;
      $("encode-csv-mapper").classList.remove("hidden");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      e.target.value = "";
    }
  });

  $("btn-apply-encode-csv").addEventListener("click", () => {
    if (!state.encodeCsvData) return;
    const sCol = $("encode-csv-smiles-col").value;
    const nCol = $("encode-csv-name-col").value;
    const lines = state.encodeCsvData.rows
      .map((r, i) => {
        const smi = (r[sCol] || "").trim();
        if (!smi) return null;
        const nm = nCol && r[nCol] ? String(r[nCol]).trim() : `Mol_${i + 1}`;
        return `${nm},${smi}`;
      })
      .filter(Boolean);
    $("encode-smiles-input").value = lines.join("\n");
    runInspect();
    showToast(`已导入 ${lines.length} 个分子`);
  });

  $("btn-run-encode").addEventListener("click", async () => {
    const { smiles, names } = parseSmilesLines($("encode-smiles-input").value);
    if (!smiles.length) {
      showToast("请先输入至少一个 SMILES", "error");
      return;
    }

    const btn = $("btn-run-encode");
    btn.disabled = true;
    $("encode-progress-card").classList.remove("hidden");
    $("encode-results").classList.add("hidden");
    $("encode-status-badge").className = "badge badge-running";
    $("encode-status-badge").textContent = "运行中";
    $("encode-log-box").textContent = "正在提交编码任务…";

    try {
      const { job_id } = await apiJson("/api/encode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          engine: state.engine,
          smiles,
          names,
          num_conformers: Number($("enc-conformers").value) || 10,
          batch_size: Number($("enc-batch").value) || 16,
          chunk_size: Number($("enc-chunk").value) || 200,
          n_jobs: Number($("enc-jobs").value) || 4,
          save_prefix: $("enc-prefix").value || "zao_embeddings",
        }),
      });

      pollJob(
        job_id,
        $("encode-log-box"),
        (res) => {
          btn.disabled = false;
          $("encode-status-badge").className = "badge badge-ok";
          $("encode-status-badge").textContent = "已完成";
          renderEncodeResults(res);
          showToast(`编码完成：成功 ${res.valid_count}/${res.total_count} 个分子`);
        },
        (errMsg) => {
          btn.disabled = false;
          $("encode-status-badge").className = "badge badge-err";
          $("encode-status-badge").textContent = "失败";
          showToast(errMsg, "error");
        }
      );
    } catch (err) {
      btn.disabled = false;
      $("encode-status-badge").className = "badge badge-err";
      $("encode-status-badge").textContent = "失败";
      showToast(err.message, "error");
    }
  });

  function renderEncodeResults(res) {
    $("encode-results").classList.remove("hidden");
    $("res-enc-valid").textContent = `${res.valid_count} / ${res.total_count}`;
    $("res-enc-dim").textContent = String(res.dim);
    $("res-enc-time").textContent = `${res.elapsed_sec}s`;
    $("res-enc-vram").textContent = `${res.peak_vram_mib} MiB`;
    $("res-enc-backend").textContent = `${engineLabel(res.engine)} (${res.conformer_backend.toUpperCase()})`;
    $("dl-enc-npy").href = `/api/download/outputs/${encodeURIComponent(res.output_npy_name)}`;
    $("dl-enc-csv").href = `/api/download/outputs/${encodeURIComponent(res.output_csv_name)}`;

    renderCosineHeatmap(res.cosine);
    renderPcaPlot(res.pca);

    $("encode-result-tbody").innerHTML = res.rows
      .map((r) => {
        const st = r.ok ? `<span class="badge badge-ok">成功</span>` : `<span class="badge badge-err">NaN</span>`;
        const prev = r.preview.length ? r.preview.join(", ") : "-";
        return `<tr>
          <td>${r.index + 1}</td>
          <td>${escapeHtml(r.name)}</td>
          <td class="mono-cell" title="${escapeHtml(r.smiles)}">${escapeHtml(r.smiles)}</td>
          <td>${st}</td>
          <td class="mono-cell">${r.norm ?? "-"}</td>
          <td class="mono-cell">${escapeHtml(prev)}</td>
        </tr>`;
      })
      .join("");
  }

  function renderCosineHeatmap(cosine) {
    const wrap = $("cosine-svg-wrap");
    const names = cosine?.names || [];
    const mat = cosine?.matrix || [];
    const n = names.length;
    if (!n) {
      wrap.innerHTML = `<div class="muted-text">有效分子不足，无法绘制相似度矩阵</div>`;
      return;
    }
    const padLeft = 82;
    const padTop = 18;
    const cell = Math.max(12, Math.min(34, Math.floor(280 / n)));
    const w = padLeft + n * cell + 20;
    const h = padTop + n * cell + 76;

    let rects = "";
    let labels = "";
    for (let i = 0; i < n; i++) {
      const shortName = names[i].length > 10 ? names[i].slice(0, 9) + "…" : names[i];
      labels += `<text x="${padLeft - 6}" y="${padTop + i * cell + cell * 0.68}" text-anchor="end" font-size="10.5" fill="#475569">${escapeHtml(shortName)}</text>`;
      labels += `<text x="${padLeft + i * cell + cell / 2}" y="${padTop + n * cell + 12}" text-anchor="end" transform="rotate(-40 ${padLeft + i * cell + cell / 2} ${padTop + n * cell + 12})" font-size="10.5" fill="#475569">${escapeHtml(shortName)}</text>`;
      for (let j = 0; j < n; j++) {
        const val = mat[i][j];
        const t = Math.max(0, Math.min(1, (val + 0.1) / 1.1));
        const r = Math.round(240 - t * 225);
        const g = Math.round(249 - t * 131);
        const b = Math.round(248 - t * 138);
        rects += `<rect x="${padLeft + j * cell}" y="${padTop + i * cell}" width="${cell - 1}" height="${cell - 1}" rx="2" fill="rgb(${r},${g},${b})" data-i="${i}" data-j="${j}" data-v="${val.toFixed(4)}"></rect>`;
      }
    }

    wrap.innerHTML = `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${rects}${labels}</svg>`;
    wrap.querySelectorAll("rect").forEach((rect) => {
      rect.addEventListener("mouseenter", () => {
        const i = Number(rect.dataset.i);
        const j = Number(rect.dataset.j);
        $("cos-hover-info").textContent = `${names[i]} vs ${names[j]} : cos = ${rect.dataset.v}`;
      });
    });
  }

  function renderPcaPlot(pca) {
    const wrap = $("pca-svg-wrap");
    const pts = pca?.points || [];
    if (!pts.length) {
      wrap.innerHTML = `<div class="muted-text">有效分子不足，无法绘制 PCA</div>`;
      return;
    }
    const w = 440;
    const h = 300;
    const pad = 42;
    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const rawSpanX = maxX - minX > 1e-6 ? maxX - minX : 1;
    const rawSpanY = maxY - minY > 1e-6 ? maxY - minY : 1;
    const padMinX = minX - rawSpanX * 0.1;
    const padSpanX = rawSpanX * 1.2;
    const padMinY = minY - rawSpanY * 0.1;
    const padSpanY = rawSpanY * 1.2;

    const mapX = (x) => pad + ((x - padMinX) / padSpanX) * (w - pad * 2);
    const mapY = (y) => h - pad - ((y - padMinY) / padSpanY) * (h - pad * 2);

    const r0 = ((pca.explained_ratio?.[0] || 0) * 100).toFixed(1);
    const r1 = ((pca.explained_ratio?.[1] || 0) * 100).toFixed(1);

    let circles = "";
    pts.forEach((p) => {
      const cxNum = mapX(p.x);
      const cyNum = mapY(p.y);
      const cx = cxNum.toFixed(1);
      const cy = cyNum.toFixed(1);
      const shortName = p.name.length > 12 ? p.name.slice(0, 11) + "…" : p.name;
      circles += `<circle cx="${cx}" cy="${cy}" r="6" fill="#0f766e" fill-opacity="0.85" stroke="#ffffff" stroke-width="1.5" data-name="${escapeHtml(p.name)}" data-smi="${escapeHtml(p.smiles)}" data-norm="${p.norm?.toFixed(2) ?? '-'}"></circle>`;
      if (pts.length <= 25) {
        const flipLeft = cxNum > w - pad - 72;
        const tx = (flipLeft ? cxNum - 9 : cxNum + 9).toFixed(1);
        const anchor = flipLeft ? "end" : "start";
        circles += `<text x="${tx}" y="${(cyNum + 3.5).toFixed(1)}" text-anchor="${anchor}" font-size="10.5" fill="#334155">${escapeHtml(shortName)}</text>`;
      }
    });

    wrap.innerHTML = `
      <svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
        <rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" fill="#ffffff" stroke="#cbd5e1"></rect>
        <text x="${w / 2}" y="${h - 10}" text-anchor="middle" font-size="11.5" fill="#475569">PC1 (${r0}%)</text>
        <text x="14" y="${h / 2}" text-anchor="middle" transform="rotate(-90 14 ${h / 2})" font-size="11.5" fill="#475569">PC2 (${r1}%)</text>
        ${circles}
      </svg>`;

    wrap.querySelectorAll("circle").forEach((c) => {
      c.addEventListener("mouseenter", () => {
        $("pca-hover-info").textContent = `${c.dataset.name} (L2=${c.dataset.norm})`;
      });
    });
  }

  // ---------------------------------------------------------------------------
  // Tab 2: Train & Predict
  // ---------------------------------------------------------------------------

  $("btn-load-esol-demo").addEventListener("click", () => {
    if (!state.presets) return;
    const rows = state.presets.train_demo_esol;
    state.trainDataset = {
      smiles: rows.map((r) => r.smiles),
      y: rows.map((r) => r.logS),
      names: rows.map((r) => r.name),
    };
    $("tr-task-type").value = "regression";
    $("tr-model-name").value = "esol_solubility_model";
    $("tr-cv").value = "5";
    $("train-csv-mapper").classList.add("hidden");
    $("train-dataset-status").textContent = `已载入 ESOL 水溶性示例：${rows.length} 个分子 (目标: logS)`;
    showToast("已载入 24 个分子的 ESOL 水溶性示例数据集");
  });

  $("train-file-input").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const data = await apiJson("/api/parse-csv", { method: "POST", body: fd });
      state.trainCsvData = data;
      $("train-smiles-col").innerHTML = data.columns.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
      $("train-smiles-col").value = data.smiles_col;
      $("train-target-col").innerHTML = data.columns.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
      if (data.target_candidates.length) {
        $("train-target-col").value = data.target_candidates[0];
      }
      $("train-csv-mapper").classList.remove("hidden");
      $("train-dataset-status").textContent = `已读取 ${file.name} (${data.row_count} 行)，请选择列`;
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      e.target.value = "";
    }
  });

  $("btn-apply-train-csv").addEventListener("click", () => {
    if (!state.trainCsvData) return;
    const sCol = $("train-smiles-col").value;
    const tCol = $("train-target-col").value;
    const smiles = [];
    const y = [];
    const isReg = $("tr-task-type").value === "regression";
    state.trainCsvData.rows.forEach((r) => {
      const smi = (r[sCol] || "").trim();
      const rawY = (r[tCol] || "").trim();
      if (!smi || rawY === "") return;
      if (isReg) {
        const num = Number(rawY);
        if (!Number.isFinite(num)) return;
        smiles.push(smi);
        y.push(num);
      } else {
        smiles.push(smi);
        y.push(rawY);
      }
    });
    state.trainDataset = { smiles, y, names: smiles.map((_, i) => `Row_${i + 1}`) };
    $("train-dataset-status").textContent = `已就绪：${smiles.length} 条有效样本 (${sCol} → ${tCol})`;
    showToast(`训练数据已就绪：${smiles.length} 条`);
  });

  $("btn-run-train").addEventListener("click", async () => {
    if (!state.trainDataset || !state.trainDataset.smiles.length) {
      showToast("请先载入 ESOL 示例或导入训练 CSV", "error");
      return;
    }
    const btn = $("btn-run-train");
    btn.disabled = true;
    $("train-progress-wrap").classList.remove("hidden");
    $("train-results").classList.add("hidden");
    $("train-status-badge").className = "badge badge-running";
    $("train-status-badge").textContent = "训练中";
    $("train-log-box").textContent = "正在启动骨架交叉验证与 Optuna 调参…";

    try {
      const { job_id } = await apiJson("/api/train", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          engine: state.engine,
          smiles: state.trainDataset.smiles,
          y: state.trainDataset.y,
          task_type: $("tr-task-type").value,
          model_name: $("tr-model-name").value || "zao_model",
          n_trials: Number($("tr-trials").value) || 10,
          cv: Number($("tr-cv").value) || 5,
          search_blocks: $("tr-search-blocks").checked,
          use_zao: $("tr-use-zao").checked,
          use_mordred: $("tr-use-mordred").checked,
          batch_size: Number($("tr-batch").value) || 16,
          chunk_size: state.engine === "wsl2" ? 200 : 500,
          n_jobs: Number($("tr-jobs").value) || 4,
        }),
      });

      pollJob(
        job_id,
        $("train-log-box"),
        (res) => {
          btn.disabled = false;
          $("train-status-badge").className = "badge badge-ok";
          $("train-status-badge").textContent = "训练完成";
          renderTrainResults(res);
          showToast(`模型 ${res.model_name} 训练并保存成功`);
        },
        (errMsg) => {
          btn.disabled = false;
          $("train-status-badge").className = "badge badge-err";
          $("train-status-badge").textContent = "失败";
          showToast(errMsg, "error");
        }
      );
    } catch (err) {
      btn.disabled = false;
      $("train-status-badge").className = "badge badge-err";
      $("train-status-badge").textContent = "失败";
      showToast(err.message, "error");
    }
  });

  function renderTrainResults(res) {
    $("train-results").classList.remove("hidden");
    const metricItems = [
      `<div class="metric-box"><span class="metric-label">耗时</span><strong>${res.elapsed_sec}s</strong></div>`,
      `<div class="metric-box"><span class="metric-label">CV (SVM / LGB)</span><strong>${res.cv_scores?.kernel ?? "-"} / ${res.cv_scores?.trees ?? "-"}</strong></div>`,
    ];
    Object.entries(res.metrics || {}).forEach(([k, v]) => {
      metricItems.push(`<div class="metric-box"><span class="metric-label">${escapeHtml(k.toUpperCase())}</span><strong>${v}</strong></div>`);
    });
    $("train-metrics-strip").innerHTML = metricItems.join("");

    const blockLines = Object.entries(res.blocks || {}).map(
      ([learner, list]) => `<strong>${escapeHtml(learner)}</strong> 选定特征块: ${list.map((b) => `<code>${escapeHtml(b)}</code>`).join(" ")}`
    );
    $("train-blocks-wrap").innerHTML = blockLines.join("<br>");

    const wrap = $("parity-svg-wrap");
    if (res.parity && res.parity.length) {
      const pts = res.parity;
      const w = 380;
      const h = 250;
      const pad = 38;
      const vals = pts.flatMap((p) => [p.actual, p.predicted]);
      const lo = Math.min(...vals);
      const hi = Math.max(...vals);
      const span = hi - lo > 1e-6 ? hi - lo : 1;
      const mx = (v) => pad + ((v - lo) / span) * (w - pad * 2);
      const my = (v) => h - pad - ((v - lo) / span) * (h - pad * 2);

      const dots = pts
        .map(
          (p) =>
            `<circle cx="${mx(p.actual).toFixed(1)}" cy="${my(p.predicted).toFixed(1)}" r="4.5" fill="#0f766e" fill-opacity="0.8"><title>实测=${p.actual.toFixed(2)}, 预测=${p.predicted.toFixed(2)}</title></circle>`
        )
        .join("");

      wrap.innerHTML = `
        <svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
          <rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" fill="#ffffff" stroke="#cbd5e1"></rect>
          <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${pad}" stroke="#94a3b8" stroke-dasharray="4 4"></line>
          <text x="${w / 2}" y="${h - 10}" text-anchor="middle" font-size="11" fill="#475569">实测值 (Actual)</text>
          <text x="14" y="${h / 2}" text-anchor="middle" transform="rotate(-90 14 ${h / 2})" font-size="11" fill="#475569">预测值 (Predicted)</text>
          ${dots}
        </svg>`;
    } else {
      wrap.innerHTML = `<div class="muted-text">分类模型训练完成，可在右侧面板直接预测新分子。</div>`;
    }
  }

  $("btn-run-predict").addEventListener("click", async () => {
    const modelName = $("pred-model-select").value;
    if (!modelName) {
      showToast("请先选择或训练一个模型", "error");
      return;
    }
    const { smiles, names } = parseSmilesLines($("pred-smiles-input").value);
    if (!smiles.length) {
      showToast("请输入待预测的 SMILES", "error");
      return;
    }
    const btn = $("btn-run-predict");
    btn.disabled = true;
    $("pred-progress-wrap").classList.remove("hidden");
    $("pred-results").classList.add("hidden");
    $("pred-log-box").textContent = "正在加载模型并计算预测结果…";

    try {
      const { job_id } = await apiJson("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_name: modelName, smiles, names }),
      });

      pollJob(
        job_id,
        $("pred-log-box"),
        (res) => {
          btn.disabled = false;
          $("pred-results").classList.remove("hidden");
          $("dl-pred-csv").href = `/api/download/outputs/${encodeURIComponent(res.output_csv_name)}`;
          $("dl-pred-csv").classList.remove("hidden");
          $("pred-result-tbody").innerHTML = res.rows
            .map(
              (r) => `<tr>
                <td>${r.index + 1}</td>
                <td>${escapeHtml(r.name)}</td>
                <td class="mono-cell">${escapeHtml(r.smiles)}</td>
                <td class="mono-cell"><strong>${r.prediction === null ? "NaN" : escapeHtml(r.prediction)}</strong></td>
              </tr>`
            )
            .join("");
          showToast(`预测完成，耗时 ${res.elapsed_sec}s`);
        },
        (errMsg) => {
          btn.disabled = false;
          showToast(errMsg, "error");
        }
      );
    } catch (err) {
      btn.disabled = false;
      showToast(err.message, "error");
    }
  });

  // ---------------------------------------------------------------------------
  // Tab 3: Scaffold Split
  // ---------------------------------------------------------------------------

  $("scaf-mode").addEventListener("change", () => {
    const isKfold = $("scaf-mode").value === "kfold";
    $("scaf-param-label").textContent = isKfold ? "折数" : "测试集比例";
    if (isKfold) {
      $("scaf-param").min = "2";
      $("scaf-param").max = "20";
      $("scaf-param").step = "1";
      $("scaf-param").value = "4";
    } else {
      $("scaf-param").min = "0.1";
      $("scaf-param").max = "0.8";
      $("scaf-param").step = "0.05";
      $("scaf-param").value = "0.25";
    }
  });

  $("btn-load-scaffold-preset").addEventListener("click", () => {
    if (!state.presets) return;
    $("scaffold-smiles-input").value = state.presets.scaffold_preset
      .map((x) => `${x.name},${x.smiles}`)
      .join("\n");
    showToast("已载入 12 个骨架对照分子");
  });

  $("btn-run-scaffold").addEventListener("click", async () => {
    const { smiles, names } = parseSmilesLines($("scaffold-smiles-input").value);
    if (!smiles.length) {
      showToast("请先输入 SMILES 列表", "error");
      return;
    }
    const mode = $("scaf-mode").value;
    const paramVal = Number($("scaf-param").value);
    try {
      const res = await apiJson("/api/scaffold", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          smiles,
          names,
          scaffold_type: $("scaf-type").value,
          split_mode: mode,
          n_splits: mode === "kfold" ? Math.round(paramVal) : 5,
          test_size: mode === "shuffle" ? paramVal : 0.2,
        }),
      });
      $("scaffold-results").classList.remove("hidden");
      $("scaf-stat-total").textContent = String(res.total_molecules);
      $("scaf-stat-unique").textContent = String(res.unique_scaffolds);
      $("scaf-stat-max").textContent = `${res.max_cluster_count} 个 (${res.max_cluster_pct}%)`;
      $("dl-scaf-csv").href = `/api/download/outputs/${encodeURIComponent(res.output_csv_name)}`;

      $("scaffold-svg-grid").innerHTML = res.top_scaffolds
        .map(
          (s) => `
          <div class="mol-card">
            <div class="mol-svg-box">${s.svg || `<span class="muted-text">无环结构</span>`}</div>
            <div class="mol-title" title="${escapeHtml(s.label)}">${escapeHtml(s.label)}</div>
            <div class="mol-meta">包含分子数: ${s.count}</div>
          </div>`
        )
        .join("");

      $("scaffold-result-tbody").innerHTML = res.rows
        .map(
          (r) => `<tr>
            <td>${r.index + 1}</td>
            <td>${escapeHtml(r.name)}</td>
            <td class="mono-cell">${escapeHtml(r.smiles)}</td>
            <td class="mono-cell">${escapeHtml(r.scaffold)}</td>
            <td><span class="badge badge-ok">${escapeHtml(r.split)}</span></td>
          </tr>`
        )
        .join("");
      refreshSystem();
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  // ---------------------------------------------------------------------------
  // Tab 4: EGMOF Inverse Design & ZAO 4D Bridge
  // ---------------------------------------------------------------------------

  function parseMofTextarea(text) {
    const mofs = [];
    const lines = text.split(/\r?\n/);
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i].trim();
      if (!line || line.startsWith("#")) continue;
      if (i === 0 && /^filename\s*,/i.test(line)) continue;
      if (line.includes(",")) {
        const parts = line.split(",").map((p) => p.trim());
        const filename = parts[0];
        if (!filename) continue;
        const wmse = parts[1] !== undefined && parts[1] !== "" && !Number.isNaN(Number(parts[1])) ? Number(parts[1]) : null;
        const pred_value = parts[2] !== undefined && parts[2] !== "" && !Number.isNaN(Number(parts[2])) ? Number(parts[2]) : null;
        mofs.push({ filename, wmse, pred_value });
      } else {
        mofs.push({ filename: line, wmse: null, pred_value: null });
      }
    }
    return mofs;
  }

  function formatMofTextarea(mofs) {
    return (mofs || [])
      .map((m) => {
        if (m.wmse === null && m.pred_value === null) return m.filename;
        const w = m.wmse === null || m.wmse === undefined ? "" : Number(m.wmse).toFixed(4);
        const p = m.pred_value === null || m.pred_value === undefined ? "" : Number(m.pred_value).toFixed(4);
        return `${m.filename},${w},${p}`;
      })
      .join("\n");
  }

  function renderEgmofStatus(status) {
    state.egmofStatus = status;
    $("egmof-catalog-pill").textContent = `内置 ${status.catalog_organic_count ?? 0} 个 EGMOF 有机单元目录`;

    $("egmof-pill-bin").textContent = status.binary_found
      ? `egmof-rs: 已就绪 (${status.binary_version || "CLI"})`
      : "egmof-rs: 未检测到";
    $("egmof-pill-models").textContent = status.models_ready
      ? `ONNX 模型: 就绪${status.has_rf_model ? " (+RF)" : ""}`
      : `ONNX 模型: 缺失 (${(status.missing_model_files || []).length} 项)`;
    $("egmof-pill-selfies").textContent = status.selfies_installed
      ? "SELFIES 解码: 已安装"
      : "SELFIES 解码: 未安装";
    $("egmof-pill-cif").textContent = status.cif_builder_ready
      ? "CIF 组装环境: 已就绪"
      : "CIF 组装环境: 可选未配置";

    const cfg = status.config || {};
    $("cfg-egmof-bin").value = cfg.egmof_rs_bin || status.binary_path || "";
    $("cfg-egmof-models").value = cfg.models_dir || status.models_dir || "";
    $("cfg-egmof-repo").value = cfg.egmof_repo_dir || status.egmof_repo_dir || "";
    $("cfg-egmof-python").value = cfg.egmof_python_bin || status.egmof_python_bin || "";

    const devSel = $("egmof-device");
    const prevDev = devSel.value;
    const devs = status.available_devices || ["auto", "cpu"];
    devSel.innerHTML = devs.map((d) => `<option value="${escapeHtml(d)}">${escapeHtml(d)}</option>`).join("");
    devSel.value = devs.includes(prevDev) ? prevDev : status.default_device || "auto";

    $("btn-run-egmof-gen").disabled = !(status.binary_found && status.models_ready);
    $("btn-run-egmof-gen").title =
      status.binary_found && status.models_ready
        ? "调用 egmof-rs 子进程进行条件生成"
        : "需先配置 egmof-rs 可执行文件与 ONNX models 目录（仍可使用右侧示例或导入 CSV 提取配体）";

    $("btn-egmof-build-cif").disabled = !status.cif_builder_ready;
    $("btn-egmof-build-cif").title = status.cif_builder_ready
      ? "在隔离 EGMOF Python 环境中调用 PORMAKE 生成 .cif"
      : "需先在上方配置独立的 EGMOF 仓库与 Python 环境";
  }

  async function refreshEgmofStatus() {
    try {
      const status = await apiJson("/api/egmof/status");
      renderEgmofStatus(status);
    } catch {
      // ignore if backend starting
    }
  }

  $("btn-egmof-refresh").addEventListener("click", async () => {
    await refreshEgmofStatus();
    showToast("已刷新 EGMOF 引擎状态");
  });

  $("btn-save-egmof-config").addEventListener("click", async () => {
    try {
      const status = await apiJson("/api/egmof/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          egmof_rs_bin: $("cfg-egmof-bin").value.trim(),
          models_dir: $("cfg-egmof-models").value.trim(),
          egmof_repo_dir: $("cfg-egmof-repo").value.trim(),
          egmof_python_bin: $("cfg-egmof-python").value.trim(),
        }),
      });
      renderEgmofStatus(status);
      showToast("EGMOF 路径配置已保存并重新检测");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  function renderEgmofMofs(mofs, metrics = null, mofCsvName = null) {
    state.egmofMofs = mofs || [];
    state.egmofMofCsvName = mofCsvName;
    if (!state.egmofMofs.length) {
      $("egmof-mof-results").classList.add("hidden");
      return;
    }
    $("egmof-mof-results").classList.remove("hidden");

    const metricBoxes = [
      `<div class="metric-box"><span class="metric-label">候选 MOF 数</span><strong>${state.egmofMofs.length}</strong></div>`,
    ];
    if (metrics && metrics.total_gen_sec !== undefined) {
      metricBoxes.push(`<div class="metric-box"><span class="metric-label">生成总耗时</span><strong>${metrics.total_gen_sec}s</strong></div>`);
    }
    if (metrics && metrics.passed !== undefined) {
      metricBoxes.push(`<div class="metric-box"><span class="metric-label">通过 WMSE</span><strong>${metrics.passed} / ${metrics.total}</strong></div>`);
    }
    if (metrics && metrics.pred_mean !== undefined) {
      metricBoxes.push(`<div class="metric-box"><span class="metric-label">预测均值</span><strong>${metrics.pred_mean} ± ${metrics.pred_std}</strong></div>`);
    }
    $("egmof-mof-metrics").innerHTML = metricBoxes.join("");

    if (mofCsvName) {
      $("dl-egmof-mof-csv").href = `/api/download/outputs/${encodeURIComponent(mofCsvName)}`;
      $("dl-egmof-mof-csv").classList.remove("hidden");
    } else {
      $("dl-egmof-mof-csv").classList.add("hidden");
    }

    $("egmof-select-all-mofs").checked = true;
    $("egmof-mof-tbody").innerHTML = state.egmofMofs
      .map((m) => {
        const metals = [...(m.metal_sbus || []), ...(m.direct_edges || [])].join(", ") || "-";
        const organics = (m.organic_labels || []).join(", ") || "-";
        const wmseTxt = m.wmse === null || m.wmse === undefined ? "-" : Number(m.wmse).toFixed(4);
        const predTxt = m.pred_value === null || m.pred_value === undefined ? "-" : Number(m.pred_value).toFixed(2);
        return `<tr>
          <td><input type="checkbox" class="egmof-mof-check" data-filename="${escapeHtml(m.filename)}" checked /></td>
          <td>${m.index + 1}</td>
          <td class="mono-cell" title="${escapeHtml(m.filename)}">${escapeHtml(m.filename)}</td>
          <td><code>${escapeHtml(m.topology || "-")}</code></td>
          <td class="mono-cell">${escapeHtml(metals)}</td>
          <td class="mono-cell">${escapeHtml(organics)}</td>
          <td class="mono-cell">${wmseTxt}</td>
          <td class="mono-cell">${predTxt}</td>
        </tr>`;
      })
      .join("");
  }

  function renderEgmofExtraction(data, metrics = null, mofCsvName = null) {
    state.egmofExtracted = data;
    renderEgmofMofs(data.mofs || [], metrics, mofCsvName);

    const linkers = data.linkers || [];
    const sum = data.summary || {};
    $("egmof-linker-empty").classList.toggle("hidden", linkers.length > 0);
    $("egmof-linker-results").classList.toggle("hidden", linkers.length === 0);

    if (!linkers.length) {
      if ((data.errors || []).length) {
        showToast(`配体提取遇到 ${data.errors.length} 个错误: ${data.errors[0].error}`, "error");
      }
      return;
    }

    $("egmof-stat-mofs").textContent = String(sum.total_mofs ?? 0);
    $("egmof-stat-linkers").textContent = String(sum.unique_linkers ?? 0);
    $("egmof-stat-novel").textContent = `${sum.known_linkers ?? 0} / ${sum.novel_linkers ?? 0}`;
    $("egmof-stat-eligible").textContent = `${sum.zao_eligible_count ?? 0} / ${sum.unique_linkers ?? 0}`;

    if (data.output_linkers_csv_name) {
      $("dl-egmof-linkers-csv").href = `/api/download/outputs/${encodeURIComponent(data.output_linkers_csv_name)}`;
      $("dl-egmof-linkers-csv").classList.remove("hidden");
    } else {
      $("dl-egmof-linkers-csv").classList.add("hidden");
    }

    // Carboxylate caps are only exact for carboxylate metal nodes (see egmof_bridge.assess_cap_confidence).
    const capConfidenceBadge = (item) => {
      if (item.cap_confidence === "high") {
        return `<span class="badge badge-ok" title="至少一个母体 MOF 使用纯羧酸根金属节点">封端可信</span>`;
      }
      if (item.cap_confidence === "low" || item.cap_confidence === "unknown") {
        const label = item.cap_confidence === "low" ? "封端近似" : "节点未知";
        return `<span class="badge badge-warn" title="${escapeHtml(item.cap_note || "")}">${label}</span>`;
      }
      return "";
    };

    $("egmof-linker-grid").innerHTML = linkers
      .map((item) => {
        const insp = item.inspection || {};
        const svgHtml = insp.svg || `<span class="muted-text">无法绘制</span>`;
        const srcBadge = item.is_novel
          ? `<span class="badge badge-info">全新 SELFIES</span>`
          : `<span class="badge badge-running">已知单元</span>`;
        const zaoBadge = insp.eligible
          ? `<span class="badge badge-ok">ZAO 可编码</span>`
          : `<span class="badge badge-warn">${escapeHtml(insp.reason || "未校验")}</span>`;
        const metaParts = [`CN=${item.cn}`, `${item.caps_applied || ""}`];
        if (insp.mw !== null && insp.mw !== undefined) metaParts.push(`MW ${insp.mw}`);
        const wmseTxt = item.best_wmse !== null && item.best_wmse !== undefined ? `WMSE ${item.best_wmse.toFixed(3)}` : "";
        return `
          <div class="mol-card">
            <div class="mol-svg-box">${svgHtml}</div>
            <div class="mol-title" title="${escapeHtml(item.linker_id)}">${escapeHtml(item.linker_id)} (${item.mof_count} MOF)</div>
            <div class="mol-meta">${escapeHtml(metaParts.filter(Boolean).join(" · "))}</div>
            <div class="mol-meta">${escapeHtml(wmseTxt || item.capped_smiles)}</div>
            <div style="display:flex;gap:4px;flex-wrap:wrap;">${srcBadge}${zaoBadge}${capConfidenceBadge(item)}</div>
          </div>`;
      })
      .join("");

    $("egmof-linker-tbody").innerHTML = linkers
      .map((item) => {
        const insp = item.inspection || {};
        const srcLabel = item.is_novel ? `<span class="badge badge-info">全新 SELFIES</span>` : `<span class="badge badge-running">已知单元</span>`;
        const zaoLabel = insp.eligible
          ? `<span class="badge badge-ok">通过 (${insp.mw ?? "-"} Da)</span>`
          : `<span class="badge badge-warn">${escapeHtml(insp.reason || "未通过")}</span>`;
        const topSrc = (item.source_mofs || [])[0];
        const provTxt = topSrc
          ? `${item.mof_count} 个 MOF (例: ${topSrc.filename}${topSrc.wmse !== null ? `, WMSE=${topSrc.wmse.toFixed(3)}` : ""}${topSrc.pred_value !== null ? `, pred=${topSrc.pred_value.toFixed(2)}` : ""})`
          : "-";
        return `<tr>
          <td>${item.index + 1}</td>
          <td><strong>${escapeHtml(item.linker_id)}</strong></td>
          <td>${srcLabel}</td>
          <td>${item.cn}</td>
          <td class="mono-cell">${escapeHtml(item.caps_applied || "-")} ${capConfidenceBadge(item)}</td>
          <td class="mono-cell" title="${escapeHtml(item.capped_smiles)}">${escapeHtml(item.capped_smiles)}</td>
          <td class="mono-cell" title="${escapeHtml(provTxt)}">${escapeHtml(provTxt)}</td>
          <td>${zaoLabel}</td>
        </tr>`;
      })
      .join("");
  }

  async function runExtractLinkers(metrics = null, mofCsvName = null) {
    const mofs = parseMofTextarea($("egmof-mof-input").value);
    if (!mofs.length) {
      showToast("请先载入示例 MOF、导入 CSV 或输入 MOF 序列", "error");
      return;
    }
    try {
      const data = await apiJson("/api/egmof/extract-linkers", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mofs,
          capping_mode: $("egmof-cap-mode").value,
          deduplicate: $("egmof-dedup").checked,
          save_csv: true,
        }),
      });
      renderEgmofExtraction(data, metrics, mofCsvName);
      refreshSystem();
      showToast(
        `提取完成：${data.summary.unique_linkers} 个独特有机配体（${data.summary.zao_eligible_count} 个通过 ZAO 校验）`
      );
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  $("btn-load-egmof-demo").addEventListener("click", async () => {
    try {
      const data = await apiJson("/api/egmof/demo");
      $("egmof-mof-input").value = formatMofTextarea(data.mofs || []);
      await runExtractLinkers();
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("egmof-file-input").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const data = await apiJson("/api/egmof/parse-mof-csv", { method: "POST", body: fd });
      $("egmof-mof-input").value = formatMofTextarea(data.mofs || []);
      await runExtractLinkers();
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      e.target.value = "";
    }
  });

  $("btn-extract-linkers").addEventListener("click", () => runExtractLinkers());
  $("egmof-cap-mode").addEventListener("change", () => {
    if ($("egmof-mof-input").value.trim()) {
      runExtractLinkers(null, state.egmofMofCsvName);
    }
  });
  $("egmof-dedup").addEventListener("change", () => {
    if ($("egmof-mof-input").value.trim()) {
      runExtractLinkers(null, state.egmofMofCsvName);
    }
  });

  $("egmof-select-all-mofs").addEventListener("change", (e) => {
    const checked = e.target.checked;
    document.querySelectorAll(".egmof-mof-check").forEach((cb) => {
      cb.checked = checked;
    });
  });

  // Cancellable EGMOF subprocess jobs: POST /api/jobs/{id}/cancel kills the whole process tree.
  const egmofActiveJobs = { gen: null, cif: null };

  function setEgmofCancelVisible(kind, jobId) {
    egmofActiveJobs[kind] = jobId;
    const btn = $(kind === "gen" ? "btn-cancel-egmof-gen" : "btn-cancel-egmof-cif");
    btn.classList.toggle("hidden", !jobId);
    btn.disabled = false;
  }

  async function cancelEgmofJob(kind) {
    const jobId = egmofActiveJobs[kind];
    if (!jobId) return;
    const btn = $(kind === "gen" ? "btn-cancel-egmof-gen" : "btn-cancel-egmof-cif");
    btn.disabled = true;
    try {
      await apiJson(`/api/jobs/${jobId}/cancel`, { method: "POST" });
    } catch (err) {
      btn.disabled = false;
      showToast(err.message, "error");
    }
  }

  $("btn-cancel-egmof-gen").addEventListener("click", () => cancelEgmofJob("gen"));
  $("btn-cancel-egmof-cif").addEventListener("click", () => cancelEgmofJob("cif"));

  $("btn-run-egmof-gen").addEventListener("click", async () => {
    const btn = $("btn-run-egmof-gen");
    btn.disabled = true;
    $("egmof-gen-progress-wrap").classList.remove("hidden");
    $("egmof-gen-status-badge").className = "badge badge-running";
    $("egmof-gen-status-badge").textContent = "运行中";
    $("egmof-gen-log-box").textContent = "正在准备启动 egmof-rs…";
    $("dl-egmof-cif-zip").classList.add("hidden");

    try {
      const { job_id } = await apiJson("/api/egmof/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          target: Number($("egmof-target").value) || 25.0,
          num_samples: Number($("egmof-num-samples").value) || 64,
          sampler: $("egmof-sampler").value,
          steps: Number($("egmof-steps").value) || 50,
          topk: Number($("egmof-topk").value) || 5,
          wmse_target: Number($("egmof-wmse-target").value) || 0.5,
          device: $("egmof-device").value || "auto",
          seed: Number($("egmof-seed").value) || 42,
          capping_mode: $("egmof-cap-mode").value,
          deduplicate: $("egmof-dedup").checked,
          timeout_sec: Number($("egmof-timeout").value) || 1800,
        }),
      });
      setEgmofCancelVisible("gen", job_id);

      pollJob(
        job_id,
        $("egmof-gen-log-box"),
        (res) => {
          setEgmofCancelVisible("gen", null);
          btn.disabled = false;
          $("egmof-gen-status-badge").className = "badge badge-ok";
          $("egmof-gen-status-badge").textContent = "已完成";
          $("egmof-mof-input").value = formatMofTextarea(res.raw_mofs || []);
          renderEgmofExtraction(res, res.metrics || null, res.mof_csv_name || null);
          showToast(`egmof-rs 生成完成：有效 MOF ${res.mofs_count} 个，提取配体 ${res.summary?.unique_linkers ?? 0} 个`);
        },
        (errMsg, info) => {
          setEgmofCancelVisible("gen", null);
          btn.disabled = false;
          const cancelled = Boolean(info && info.cancelled);
          $("egmof-gen-status-badge").className = cancelled ? "badge badge-warn" : "badge badge-err";
          $("egmof-gen-status-badge").textContent = cancelled ? "已取消" : "失败";
          showToast(errMsg, cancelled ? "info" : "error");
        }
      );
    } catch (err) {
      btn.disabled = false;
      $("egmof-gen-status-badge").className = "badge badge-err";
      $("egmof-gen-status-badge").textContent = "失败";
      showToast(err.message, "error");
    }
  });

  $("btn-egmof-build-cif").addEventListener("click", async () => {
    const selected = Array.from(document.querySelectorAll(".egmof-mof-check:checked")).map(
      (cb) => cb.getAttribute("data-filename")
    ).filter(Boolean);
    if (!selected.length) {
      showToast("请先勾选至少一个要组装 .cif 的 MOF", "error");
      return;
    }

    const btn = $("btn-egmof-build-cif");
    btn.disabled = true;
    $("egmof-cif-progress-wrap").classList.remove("hidden");
    $("egmof-cif-log-box").textContent = `正在隔离环境中组装 ${selected.length} 个 MOF 晶体…`;
    $("dl-egmof-cif-zip").classList.add("hidden");

    try {
      const { job_id } = await apiJson("/api/egmof/build-cif", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mof_names: selected,
          opt_engine: $("egmof-cif-opt").value || "mmff",
          timeout_sec: Number($("egmof-timeout").value) || 1800,
        }),
      });
      setEgmofCancelVisible("cif", job_id);

      pollJob(
        job_id,
        $("egmof-cif-log-box"),
        (res) => {
          setEgmofCancelVisible("cif", null);
          btn.disabled = false;
          $("dl-egmof-cif-zip").href = `/api/download/outputs/${encodeURIComponent(res.zip_filename)}`;
          $("dl-egmof-cif-zip").classList.remove("hidden");
          showToast(`CIF 组装完成：成功 ${res.success_count}/${res.requested_count}`);
        },
        (errMsg, info) => {
          setEgmofCancelVisible("cif", null);
          btn.disabled = false;
          showToast(errMsg, info && info.cancelled ? "info" : "error");
        }
      );
    } catch (err) {
      btn.disabled = false;
      showToast(err.message, "error");
    }
  });

  function sendLinkersToZao(targetMode) {
    const linkers = state.egmofExtracted?.linkers || [];
    if (!linkers.length) {
      showToast("请先提取有机配体后再发送至 ZAO", "error");
      return;
    }
    const onlyEligible = $("egmof-only-eligible").checked;
    const filtered = onlyEligible
      ? linkers.filter((item) => item.inspection?.eligible)
      : linkers;
    if (!filtered.length) {
      showToast("当前没有通过 ZAO 校验的配体（可取消勾选过滤后尝试）", "error");
      return;
    }
    const lines = filtered.map((item) => `${item.linker_id},${item.capped_smiles}`).join("\n");

    if (targetMode === "encode") {
      $("encode-smiles-input").value = lines;
      $("encode-csv-mapper").classList.add("hidden");
      $("enc-prefix").value = "egmof_linkers_zao";
      activateTab("tab-btn-encode");
      runInspect();
      showToast(`已将 ${filtered.length} 个配体送入「分子编码与分析」`);
    } else if (targetMode === "predict") {
      $("pred-smiles-input").value = lines;
      activateTab("tab-btn-train");
      showToast(`已将 ${filtered.length} 个配体送入「性质预测建模」，请选择模型后点击开始预测`);
    } else if (targetMode === "scaffold") {
      $("scaffold-smiles-input").value = lines;
      activateTab("tab-btn-scaffold");
      showToast(`已将 ${filtered.length} 个配体送入「骨架划分工具」`);
    }
  }

  $("btn-send-zao-encode").addEventListener("click", () => sendLinkersToZao("encode"));
  $("btn-send-zao-predict").addEventListener("click", () => sendLinkersToZao("predict"));
  $("btn-send-zao-scaffold").addEventListener("click", () => sendLinkersToZao("scaffold"));

  // ---------------------------------------------------------------------------
  // Init
  // ---------------------------------------------------------------------------

  async function init() {
    try {
      state.presets = await apiJson("/api/presets");
    } catch {
      // ignore
    }
    await refreshSystem(false);
    await refreshEgmofStatus();
    state.systemTimer = setInterval(() => refreshSystem(false), 5000);
  }

  init();
})();
