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

  // Theme-aware colour ramp for heatmaps: interpolates --heat-lo → --heat-hi.
  function hexToRgb(hex) {
    const h = String(hex).trim().replace("#", "");
    const full = h.length === 3 ? h.split("").map((c) => c + c).join("") : h.padEnd(6, "0");
    return [0, 2, 4].map((i) => parseInt(full.slice(i, i + 2), 16) || 0);
  }

  function heatColor(t) {
    const css = getComputedStyle(document.documentElement);
    const lo = hexToRgb(css.getPropertyValue("--heat-lo") || "#eef2f6");
    const hi = hexToRgb(css.getPropertyValue("--heat-hi") || "#0f766e");
    const k = Math.max(0, Math.min(1, t));
    const mix = lo.map((v, i) => Math.round(v + (hi[i] - v) * k));
    return `rgb(${mix[0]},${mix[1]},${mix[2]})`;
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

    state.lastEncodeResult = res;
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
      labels += `<text x="${padLeft - 6}" y="${padTop + i * cell + cell * 0.68}" text-anchor="end" font-size="10.5" class="chart-label">${escapeHtml(shortName)}</text>`;
      labels += `<text x="${padLeft + i * cell + cell / 2}" y="${padTop + n * cell + 12}" text-anchor="end" transform="rotate(-40 ${padLeft + i * cell + cell / 2} ${padTop + n * cell + 12})" font-size="10.5" class="chart-label">${escapeHtml(shortName)}</text>`;
      for (let j = 0; j < n; j++) {
        const val = mat[i][j];
        const t = Math.max(0, Math.min(1, (val + 0.1) / 1.1));
        rects += `<rect x="${padLeft + j * cell}" y="${padTop + i * cell}" width="${cell - 1}" height="${cell - 1}" rx="3" fill="${heatColor(t)}" data-i="${i}" data-j="${j}" data-v="${val.toFixed(4)}"></rect>`;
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
      circles += `<circle cx="${cx}" cy="${cy}" r="6" class="chart-dot" stroke-width="1.5" data-name="${escapeHtml(p.name)}" data-smi="${escapeHtml(p.smiles)}" data-norm="${p.norm?.toFixed(2) ?? '-'}"></circle>`;
      if (pts.length <= 25) {
        const flipLeft = cxNum > w - pad - 72;
        const tx = (flipLeft ? cxNum - 9 : cxNum + 9).toFixed(1);
        const anchor = flipLeft ? "end" : "start";
        circles += `<text x="${tx}" y="${(cyNum + 3.5).toFixed(1)}" text-anchor="${anchor}" font-size="10.5" class="chart-label strong">${escapeHtml(shortName)}</text>`;
      }
    });

    wrap.innerHTML = `
      <svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
        <rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" rx="10" class="chart-frame"></rect>
        <text x="${w / 2}" y="${h - 10}" text-anchor="middle" font-size="11.5" class="chart-label">PC1 (${r0}%)</text>
        <text x="14" y="${h / 2}" text-anchor="middle" transform="rotate(-90 14 ${h / 2})" font-size="11.5" class="chart-label">PC2 (${r1}%)</text>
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
            `<circle cx="${mx(p.actual).toFixed(1)}" cy="${my(p.predicted).toFixed(1)}" r="4.5" class="chart-dot soft"><title>实测=${p.actual.toFixed(2)}, 预测=${p.predicted.toFixed(2)}</title></circle>`
        )
        .join("");

      wrap.innerHTML = `
        <svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
          <rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" rx="10" class="chart-frame"></rect>
          <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${pad}" class="chart-guide" stroke-dasharray="4 4"></line>
          <text x="${w / 2}" y="${h - 10}" text-anchor="middle" font-size="11" class="chart-label">实测值 (Actual)</text>
          <text x="14" y="${h / 2}" text-anchor="middle" transform="rotate(-90 14 ${h / 2})" font-size="11" class="chart-label">预测值 (Predicted)</text>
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
  // Shared: embedding libraries
  // ---------------------------------------------------------------------------

  const CAT_SLOTS = 8; // validated categorical slots (--cat-0 … --cat-7); beyond that → "其他"

  function catVar(id) {
    return id < CAT_SLOTS ? `var(--cat-${id})` : "var(--cat-other)";
  }

  function fmtScore(v) {
    return v === null || v === undefined ? "-" : Number(v).toFixed(3);
  }

  function libLabel(lib) {
    const n = lib.n_molecules ?? "?";
    return lib.usable ? `${lib.stem}  ·  ${n} 个分子` : `${lib.stem}  ·  不可用：${lib.reason}`;
  }

  async function loadLibraries(selectedStem) {
    let data;
    try {
      data = await apiJson("/api/libraries");
    } catch (err) {
      showToast(`读取表征库失败：${err.message}`, "error");
      return;
    }
    state.libraries = data.libraries || [];
    for (const selId of ["search-library", "cluster-library"]) {
      const sel = $(selId);
      const keep = selectedStem || sel.value;
      if (!state.libraries.length) {
        sel.innerHTML = `<option value="">outputs/ 中还没有编码结果，请先在「分子编码与分析」运行一次</option>`;
        continue;
      }
      sel.innerHTML = state.libraries
        .map((lib) => `<option value="${escapeHtml(lib.stem)}" ${lib.usable ? "" : "disabled"}>${escapeHtml(libLabel(lib))}</option>`)
        .join("");
      const firstUsable = state.libraries.find((l) => l.usable);
      const target = state.libraries.find((l) => l.stem === keep && l.usable) || firstUsable;
      if (target) sel.value = target.stem;
    }
    updateLibraryMeta("search");
    updateLibraryMeta("cluster");
    await loadLibraryMolecules();
  }

  function updateLibraryMeta(prefix) {
    const stem = $(`${prefix}-library`).value;
    const lib = (state.libraries || []).find((l) => l.stem === stem);
    $(`${prefix}-library-meta`).textContent = lib
      ? `${lib.n_molecules} 分子 · ${lib.dim} 维 · ${lib.size_kb} KB · ${lib.mtime}`
      : "";
  }

  async function loadLibraryMolecules() {
    const stem = $("search-library").value;
    const sel = $("search-query-index");
    if (!stem) {
      sel.innerHTML = "";
      return;
    }
    try {
      const data = await apiJson(`/api/libraries/${encodeURIComponent(stem)}/molecules`);
      sel.innerHTML = data.molecules
        .map(
          (m) =>
            `<option value="${m.index}" ${m.ok ? "" : "disabled"}>#${m.index + 1}  ${escapeHtml(m.name)}${m.ok ? "" : "（编码失败）"}</option>`
        )
        .join("");
    } catch (err) {
      sel.innerHTML = `<option value="">${escapeHtml(err.message)}</option>`;
    }
  }

  // ---------------------------------------------------------------------------
  // Tab: Similarity search
  // ---------------------------------------------------------------------------

  state.searchMode = "library";

  function setSearchMode(mode) {
    state.searchMode = mode;
    $("search-mode-lib").classList.toggle("active", mode === "library");
    $("search-mode-new").classList.toggle("active", mode === "new");
    $("search-query-lib-wrap").classList.toggle("hidden", mode !== "library");
    $("search-query-new-wrap").classList.toggle("hidden", mode !== "new");
    $("search-exclude-self").closest(".switch-row").classList.toggle("hidden", mode !== "library");
  }

  $("search-mode-lib").addEventListener("click", () => setSearchMode("library"));
  $("search-mode-new").addEventListener("click", () => setSearchMode("new"));
  $("search-library").addEventListener("change", () => {
    updateLibraryMeta("search");
    loadLibraryMolecules();
  });
  $("cluster-library").addEventListener("change", () => updateLibraryMeta("cluster"));
  $("btn-refresh-libraries").addEventListener("click", () => loadLibraries());

  $("search-min-score").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    $("search-min-score-val").textContent = v < 0 ? "不限" : `≥ ${v.toFixed(2)}`;
  });

  function hitCard(h, opts = {}) {
    const pct = Math.max(0, Math.min(1, Number(h.score))) * 100;
    const plate = h.svg ? h.svg : `<span class="muted-text">${escapeHtml(h.smiles ? "（未渲染）" : "无结构")}</span>`;
    const bar = opts.hideScore
      ? `<div class="muted-text" style="font-size:12px;">${opts.extra || ""}</div>`
      : `<div class="sim-bar"><div class="track"><div class="fill" style="width:${pct.toFixed(1)}%"></div></div><span class="val">${fmtScore(h.score)}</span></div>`;
    return `
      <div class="mol-card hit-card" title="${escapeHtml(h.smiles)}">
        <span class="hit-rank">#${h.rank}</span>
        <div class="paper-plate">${plate}</div>
        <div class="hit-name">${escapeHtml(h.name)}</div>
        <div class="hit-smiles">${escapeHtml(h.smiles)}</div>
        ${bar}
      </div>`;
  }

  function renderSearchResults(res) {
    $("search-results").classList.remove("hidden");
    $("search-query-strip").innerHTML = `
      <div class="paper-plate">${res.query_svg || ""}</div>
      <div>
        <div class="eyebrow">${res.query_is_new ? "新分子查询" : "库内查询"}</div>
        <div class="q-title">${escapeHtml(res.query_label)}</div>
        <div class="muted-text" style="margin-top:4px;">在 ${escapeHtml(res.library)} 的 ${res.library_size} 个可用分子中检索，返回 ${res.returned} 条</div>
      </div>`;
    $("search-result-meta").textContent = res.top_score !== null ? `最高余弦相似度 ${fmtScore(res.top_score)}` : "";
    $("search-hit-grid").innerHTML = res.hits.length
      ? res.hits.map((h) => hitCard(h)).join("")
      : `<div class="empty-state">没有满足条件的命中，试试降低最低相似度。</div>`;
    const dl = $("dl-search-csv");
    if (res.output_csv_name) {
      dl.href = `/api/download/outputs/${encodeURIComponent(res.output_csv_name)}`;
      dl.classList.remove("hidden");
    } else {
      dl.classList.add("hidden");
    }
  }

  $("btn-run-search").addEventListener("click", async () => {
    const library = $("search-library").value;
    if (!library) {
      showToast("请先选择一个表征库（需要先编码过一批分子）", "error");
      return;
    }
    const payload = {
      library,
      top_k: Number($("search-topk").value) || 12,
      min_score: Math.max(-1, Number($("search-min-score").value)),
      exclude_self: $("search-exclude-self").checked,
    };
    if (state.searchMode === "new") {
      const smi = $("search-query-smiles").value.trim();
      if (!smi) {
        showToast("请输入查询 SMILES", "error");
        return;
      }
      payload.query_smiles = smi;
    } else {
      payload.query_index = Number($("search-query-index").value);
    }
    if (payload.min_score < 0) payload.min_score = -1;

    const btn = $("btn-run-search");
    btn.disabled = true;
    $("search-progress-card").classList.remove("hidden");
    $("search-status-badge").className = "badge badge-running";
    $("search-status-badge").textContent = "运行中";
    $("search-log-box").textContent = "";
    try {
      const { job_id } = await apiJson("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      refreshQueue();
      pollJob(
        job_id,
        $("search-log-box"),
        (res) => {
          btn.disabled = false;
          $("search-status-badge").className = "badge badge-ok";
          $("search-status-badge").textContent = "完成";
          renderSearchResults(res);
          refreshQueue();
        },
        (msg) => {
          btn.disabled = false;
          $("search-status-badge").className = "badge badge-err";
          $("search-status-badge").textContent = "失败";
          showToast(msg, "error");
          refreshQueue();
        }
      );
    } catch (err) {
      btn.disabled = false;
      $("search-progress-card").classList.add("hidden");
      showToast(err.message, "error");
    }
  });

  // ---------------------------------------------------------------------------
  // Tab: Clustering & diversity picking
  // ---------------------------------------------------------------------------

  const tip = document.createElement("div");
  tip.className = "chart-tip hidden";
  document.body.appendChild(tip);

  function showTip(evt, htmlText) {
    tip.innerHTML = htmlText;
    tip.classList.remove("hidden");
    const pad = 14;
    const rect = tip.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + rect.width > window.innerWidth - 8) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 8) y = evt.clientY - rect.height - pad;
    tip.style.left = `${x}px`;
    tip.style.top = `${y}px`;
  }

  function hideTip() {
    tip.classList.add("hidden");
  }

  function clusterName(id) {
    return id < CAT_SLOTS ? `簇 ${id + 1}` : `簇 ${id + 1}（其他）`;
  }

  function renderClusterScatter(res) {
    const wrap = $("cluster-svg-wrap");
    const pts = res.pca.points || [];
    const w = 460;
    const h = 320;
    const pad = 36;
    const xs = pts.map((p) => p.x);
    const ys = pts.map((p) => p.y);
    const minX = Math.min(...xs);
    const minY = Math.min(...ys);
    const spanX = Math.max(Math.max(...xs) - minX, 1e-6);
    const spanY = Math.max(Math.max(...ys) - minY, 1e-6);
    const mx = (x) => pad + ((x - minX + spanX * 0.06) / (spanX * 1.12)) * (w - pad * 2);
    const my = (y) => h - pad - ((y - minY + spanY * 0.06) / (spanY * 1.12)) * (h - pad * 2);
    const r = pts.length > 800 ? 3.2 : pts.length > 200 ? 4.2 : 5.5;
    const r0 = ((res.pca.explained_ratio?.[0] || 0) * 100).toFixed(1);
    const r1 = ((res.pca.explained_ratio?.[1] || 0) * 100).toFixed(1);

    // Draw "其他" first so the eight named slots sit on top.
    const isOther = (i) => (pts[i].c >= CAT_SLOTS ? 0 : 1);
    const order = pts.map((p, i) => i).sort((a, b) => isOther(a) - isOther(b));
    const dots = order
      .map((i) => {
        const p = pts[i];
        return `<circle cx="${mx(p.x).toFixed(1)}" cy="${my(p.y).toFixed(1)}" r="${r}" fill="${catVar(p.c)}" stroke="var(--chart-dot-ring)" stroke-width="1.5" data-c="${p.c}" data-i="${i}"></circle>`;
      })
      .join("");

    wrap.innerHTML = `
      <svg class="scatter-svg" width="100%" viewBox="0 0 ${w} ${h}" role="img" aria-label="按簇着色的 PCA 散点图">
        <rect x="${pad}" y="${pad / 2}" width="${w - pad * 2}" height="${h - pad * 1.5}" rx="10" class="chart-frame"></rect>
        <text x="${w / 2}" y="${h - 8}" text-anchor="middle" font-size="11" class="chart-label">PC1 (${r0}%)</text>
        <text x="12" y="${h / 2}" text-anchor="middle" transform="rotate(-90 12 ${h / 2})" font-size="11" class="chart-label">PC2 (${r1}%)</text>
        ${dots}
      </svg>`;

    const svg = wrap.querySelector("svg");
    svg.querySelectorAll("circle").forEach((c) => {
      // Hit target larger than the mark.
      c.addEventListener("mousemove", (e) => {
        const p = pts[Number(c.dataset.i)];
        showTip(e, `<b>${escapeHtml(p.name)}</b><br><small>${clusterName(p.c)}</small>`);
        $("cluster-hover-info").textContent = `${p.name} · ${clusterName(p.c)}`;
      });
      c.addEventListener("mouseleave", hideTip);
    });

    // Legend: one entry per non-empty cluster, in cluster-id order (colour follows the entity).
    const ids = [...new Set(res.clusters.map((c) => c.id))].sort((a, b) => a - b);
    const sizes = Object.fromEntries(res.clusters.map((c) => [c.id, c.size]));
    const named = ids.filter((id) => id < CAT_SLOTS);
    const otherIds = ids.filter((id) => id >= CAT_SLOTS);
    let legend = named
      .map((id) => `<button type="button" data-c="${id}"><span class="swatch" style="background:${catVar(id)}"></span>簇 ${id + 1} <small class="muted-text">${sizes[id]}</small></button>`)
      .join("");
    if (otherIds.length) {
      const n = otherIds.reduce((s, id) => s + sizes[id], 0);
      legend += `<button type="button" data-c="other"><span class="swatch" style="background:var(--cat-other)"></span>其他 ${otherIds.length} 簇 <small class="muted-text">${n}</small></button>`;
    }
    $("cluster-legend").innerHTML = legend;
    let focused = null;
    $("cluster-legend").querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        const key = b.dataset.c;
        focused = focused === key ? null : key;
        $("cluster-legend").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x.dataset.c === focused));
        svg.classList.toggle("focus", focused !== null);
        svg.querySelectorAll("circle").forEach((c) => {
          const cid = Number(c.dataset.c);
          const match = focused === "other" ? cid >= CAT_SLOTS : String(cid) === focused;
          c.classList.toggle("on", focused !== null && match);
        });
        document.querySelectorAll(".cluster-row").forEach((row) => {
          const cid = Number(row.dataset.c);
          const match = focused === "other" ? cid >= CAT_SLOTS : String(cid) === focused;
          row.classList.toggle("hl", focused !== null && match);
        });
      });
    });
  }

  function renderClusterResults(res) {
    $("cluster-results").classList.remove("hidden");
    $("res-cl-n").textContent = res.n_molecules < res.library_size ? `${res.n_molecules} / ${res.library_size}` : res.n_molecules;
    $("res-cl-k").textContent = res.clusters.length;
    $("res-cl-sil").textContent = res.silhouette === null ? "n/a" : res.silhouette.toFixed(3);
    $("res-cl-sil").title = res.silhouette === null ? "分子数超过 1500 或簇数不足时不计算（O(n²)）" : "余弦距离下的平均轮廓系数，越接近 1 越分明";
    $("res-cl-spread").textContent = res.pick_spread?.min_distance === null ? "-" : res.pick_spread.min_distance.toFixed(3);

    renderClusterScatter(res);

    $("cluster-list").innerHTML = res.clusters
      .map((c) => {
        const rep = c.representative;
        return `
          <div class="cluster-row" data-c="${c.id}">
            <div class="paper-plate">${rep?.svg || ""}</div>
            <div style="min-width:0;">
              <div class="c-head"><span class="swatch" style="background:${catVar(c.id)}"></span>${clusterName(c.id)}<span class="muted-text" style="font-weight:400;">· ${c.size} 个 (${(c.share * 100).toFixed(1)}%)</span></div>
              <div class="c-sub" title="${escapeHtml(rep?.smiles || "")}">代表：${escapeHtml(rep?.name || "-")} · 簇内平均余弦 ${fmtScore(c.mean_similarity)}</div>
              <div class="share-bar"><span style="width:${(c.share * 100).toFixed(1)}%;background:${catVar(c.id)}"></span></div>
            </div>
          </div>`;
      })
      .join("");

    $("cluster-pick-meta").textContent = `${res.n_picked} 个 · 两两余弦距离最小 ${fmtScore(res.pick_spread?.min_distance)}，平均 ${fmtScore(res.pick_spread?.mean_distance)}`;
    $("cluster-pick-grid").innerHTML = res.picked
      .map((p) => hitCard(p, { hideScore: true, extra: `<span class="swatch" style="display:inline-block;vertical-align:-1px;background:${catVar(p.cluster)}"></span> ${clusterName(p.cluster)}` }))
      .join("");

    const dl = $("dl-cluster-csv");
    if (res.output_csv_name) {
      dl.href = `/api/download/outputs/${encodeURIComponent(res.output_csv_name)}`;
      dl.classList.remove("hidden");
    } else {
      dl.classList.add("hidden");
    }
  }

  $("btn-run-cluster").addEventListener("click", async () => {
    const library = $("cluster-library").value;
    if (!library) {
      showToast("请先选择一个表征库", "error");
      return;
    }
    const btn = $("btn-run-cluster");
    btn.disabled = true;
    $("cluster-progress-card").classList.remove("hidden");
    $("cluster-status-badge").className = "badge badge-running";
    $("cluster-status-badge").textContent = "运行中";
    $("cluster-log-box").textContent = "";
    try {
      const { job_id } = await apiJson("/api/cluster", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          library,
          k: Number($("cluster-k").value) || 6,
          pick_count: Number($("cluster-pick").value) || 12,
          seed: Number($("cluster-seed").value) || 0,
          max_molecules: Number($("cluster-max").value) || 4000,
        }),
      });
      pollJob(
        job_id,
        $("cluster-log-box"),
        (res) => {
          btn.disabled = false;
          $("cluster-status-badge").className = "badge badge-ok";
          $("cluster-status-badge").textContent = "完成";
          renderClusterResults(res);
        },
        (msg) => {
          btn.disabled = false;
          $("cluster-status-badge").className = "badge badge-err";
          $("cluster-status-badge").textContent = "失败";
          showToast(msg, "error");
        }
      );
    } catch (err) {
      btn.disabled = false;
      $("cluster-progress-card").classList.add("hidden");
      showToast(err.message, "error");
    }
  });

  // ---------------------------------------------------------------------------
  // Tab: Queue & history
  // ---------------------------------------------------------------------------

  const KIND_LABELS = {
    encode: "分子编码",
    train: "模型训练",
    predict: "性质预测",
    search: "相似性检索",
    cluster: "聚类与挑选",
    egmof_generate: "MOF 生成",
    egmof_cif: "CIF 构建",
  };
  const STATUS_BADGE = {
    done: ["badge-ok", "成功"],
    error: ["badge-err", "失败"],
    cancelled: ["badge-warn", "已取消"],
  };
  state.historyKind = "";

  function fmtDuration(sec) {
    if (sec === null || sec === undefined) return "-";
    if (sec < 60) return `${sec.toFixed(1)} s`;
    const m = Math.floor(sec / 60);
    const s = Math.round(sec % 60);
    return m < 60 ? `${m}m ${s}s` : `${Math.floor(m / 60)}h ${m % 60}m`;
  }

  async function refreshQueue() {
    let snap;
    try {
      snap = await apiJson("/api/queue");
    } catch {
      return;
    }
    const busy = Boolean(snap.running);
    const waiting = snap.queued.length;
    const pill = $("btn-queue-pill");
    pill.classList.toggle("busy", busy);
    $("queue-pill-text").textContent = busy ? snap.running.label : "队列空闲";
    $("queue-pill-count").textContent = waiting ? `+${waiting}` : busy ? "1" : "0";
    $("queue-progress").classList.toggle("active", busy);
    const badge = $("nav-queue-badge");
    badge.textContent = String(snap.total);
    badge.classList.toggle("hidden", snap.total === 0);

    $("queue-meta").textContent = busy ? `运行中 1 · 等待 ${waiting}` : "空闲";
    const now = $("queue-now");
    now.classList.toggle("busy", busy);
    now.innerHTML = busy
      ? `<span class="eyebrow">Now running · ${escapeHtml(KIND_LABELS[snap.running.kind] || snap.running.kind)}</span>
         <span class="qn-title">${escapeHtml(snap.running.label)}</span>
         <span class="qn-time">${fmtDuration(snap.running.running_sec)}</span>
         <span class="muted-text">任务 ${escapeHtml(snap.running.job_id)}</span>`
      : `<span class="eyebrow">Now running</span><span class="qn-title">空闲</span><span class="muted-text">提交编码、训练、预测或 EGMOF 任务后会在这里显示</span>`;
    $("queue-list").innerHTML = waiting
      ? snap.queued
          .map(
            (q) => `<div class="queue-item"><span class="qi-pos">#${q.position}</span><span>${escapeHtml(q.label)} <span class="muted-text">· ${escapeHtml(KIND_LABELS[q.kind] || q.kind)}</span></span><span class="muted-text" style="font-family:var(--font-mono);font-size:12px;">已等 ${fmtDuration(q.waiting_sec)}</span></div>`
          )
          .join("")
      : `<div class="empty-state">没有排队中的任务</div>`;

    // A job just left the queue → the history probably has a new row.
    if (state.lastQueueTotal !== undefined && snap.total < state.lastQueueTotal && $("panel-history").classList.contains("active")) {
      loadHistory();
    }
    state.lastQueueTotal = snap.total;
  }

  function historyItem(rec) {
    const [cls, label] = STATUS_BADGE[rec.status] || ["badge-muted", rec.status];
    const summary = Object.entries(rec.summary || {})
      .map(([k, v]) => `<span><b>${escapeHtml(k)}</b>${escapeHtml(v)}</span>`)
      .join("");
    const params = Object.entries(rec.params || {})
      .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(typeof v === "object" ? JSON.stringify(v) : v)}</dd>`)
      .join("");
    const files = (rec.outputs || [])
      .map((o) => `<a class="btn btn-secondary btn-sm" href="/api/download/${encodeURIComponent(o.folder)}/${encodeURIComponent(o.name)}" download>${escapeHtml(o.name)}</a>`)
      .join("");
    return `
      <details class="history-item" data-id="${escapeHtml(rec.job_id)}">
        <summary>
          <span class="h-time">${escapeHtml(rec.finished_text || "")}</span>
          <span class="h-kind">${escapeHtml(rec.kind_label || rec.kind)}</span>
          <span><span class="badge ${cls}">${escapeHtml(label)}</span></span>
          <span class="h-summary">${summary || '<span class="muted-text">—</span>'}</span>
          <span class="h-dur">${fmtDuration(rec.duration_sec)}</span>
        </summary>
        <div class="history-body">
          <div>
            <div class="eyebrow" style="margin-top:12px;">Parameters</div>
            <dl class="kv-list">${params || "<dt>—</dt><dd></dd>"}<dt>引擎</dt><dd>${escapeHtml(rec.engine || "-")}</dd><dt>任务 ID</dt><dd>${escapeHtml(rec.job_id)}</dd></dl>
          </div>
          <div>
            <div class="eyebrow" style="margin-top:12px;">Outputs</div>
            <div class="file-links">${files || '<span class="muted-text">无输出文件</span>'}</div>
            <div class="control-row" style="margin-top:14px;">
              <button type="button" class="btn btn-danger-outline btn-sm" data-del="${escapeHtml(rec.job_id)}">删除这条记录</button>
            </div>
          </div>
          ${rec.error ? `<div class="history-err">${escapeHtml(rec.error)}</div>` : ""}
        </div>
      </details>`;
  }

  async function loadHistory() {
    const params = new URLSearchParams({ limit: "100" });
    if (state.historyKind) params.set("kind", state.historyKind);
    if ($("history-status").value) params.set("status", $("history-status").value);
    let data;
    try {
      data = await apiJson(`/api/history?${params}`);
    } catch (err) {
      $("history-list").innerHTML = `<div class="empty-state">${escapeHtml(err.message)}</div>`;
      return;
    }
    const st = data.stats;
    $("history-stats").innerHTML = `
      <div class="metric-box"><span class="metric-label">历史运行</span><strong>${st.total}</strong></div>
      <div class="metric-box"><span class="metric-label">成功</span><strong>${st.by_status.done || 0}</strong></div>
      <div class="metric-box"><span class="metric-label">失败 / 取消</span><strong>${(st.by_status.error || 0) + (st.by_status.cancelled || 0)}</strong></div>
      <div class="metric-box"><span class="metric-label">累计计算时长</span><strong class="accent">${fmtDuration(st.total_runtime_sec)}</strong></div>`;

    const kinds = [["", "全部", st.total]].concat(
      Object.keys(KIND_LABELS)
        .filter((k) => st.by_kind[k])
        .map((k) => [k, KIND_LABELS[k], st.by_kind[k]])
    );
    $("history-kind-chips").innerHTML = kinds
      .map(([k, label, n]) => `<button type="button" class="chip ${state.historyKind === k ? "active" : ""}" data-kind="${k}">${label}<small>${n}</small></button>`)
      .join("");
    $("history-kind-chips").querySelectorAll(".chip").forEach((b) =>
      b.addEventListener("click", () => {
        state.historyKind = b.dataset.kind;
        loadHistory();
      })
    );

    $("history-list").innerHTML = data.records.length
      ? data.records.map(historyItem).join("")
      : `<div class="empty-state">还没有历史记录。运行一次编码、检索或聚类后会出现在这里。</div>`;
    $("history-list").querySelectorAll("[data-del]").forEach((b) =>
      b.addEventListener("click", async (e) => {
        e.preventDefault();
        try {
          await apiJson(`/api/history/${encodeURIComponent(b.dataset.del)}`, { method: "DELETE" });
          loadHistory();
        } catch (err) {
          showToast(err.message, "error");
        }
      })
    );
  }

  $("history-status").addEventListener("change", loadHistory);
  $("btn-refresh-history").addEventListener("click", () => {
    refreshQueue();
    loadHistory();
  });
  $("btn-clear-history").addEventListener("click", async () => {
    if (!confirm("确定清空全部历史记录吗？（只删除记录，不会删除 outputs/ 与 models/ 中的文件）")) return;
    try {
      const r = await apiJson("/api/history/clear", { method: "POST" });
      showToast(`已清空 ${r.removed} 条历史记录`, "success");
      loadHistory();
    } catch (err) {
      showToast(err.message, "error");
    }
  });
  $("btn-queue-pill").addEventListener("click", () => {
    activateTab("tab-btn-history");
    loadHistory();
  });

  // Lazy-load data the first time (and every time) a new tab is opened.
  $("tab-btn-search").addEventListener("click", () => loadLibraries());
  $("tab-btn-cluster").addEventListener("click", () => loadLibraries());
  $("tab-btn-history").addEventListener("click", () => {
    refreshQueue();
    loadHistory();
  });

  // Re-paint theme-dependent chart colours when the theme toggle flips.
  new MutationObserver(() => {
    if (state.lastEncodeResult) renderCosineHeatmap(state.lastEncodeResult.cosine);
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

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
    refreshQueue();
    state.queueTimer = setInterval(refreshQueue, 2000);
  }

  init();
})();
