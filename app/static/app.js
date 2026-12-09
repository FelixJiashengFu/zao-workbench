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
    lastSystem: null,
    lastSystemOk: null,
    lastInspect: null,
    lastEncodeCsvInfo: null,
    lastEncodeStatus: null,
    lastTrainDatasetInfo: null,
    lastTrainStatus: null,
    lastTrainResult: null,
    lastPredictResult: null,
    lastScaffoldResult: null,
    lastEgmofMetrics: null,
    lastEgmofGenStatus: null,
    lastLibraryMolecules: null,
    lastSearchStatus: null,
    lastSearchResult: null,
    lastClusterStatus: null,
    lastClusterResult: null,
    lastQueue: null,
    lastHistory: null,
  };

  const $ = (id) => document.getElementById(id);
  const t = (key, vars) => (window.ZAO_I18N ? window.ZAO_I18N.t(key, vars) : key);
  const tx = (str) => (window.ZAO_I18N ? window.ZAO_I18N.translateBackendText(str) : str);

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
      const err = new Error(data.detail || data.error || `HTTP ${res.status}`);
      err.status = res.status;
      throw err;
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
    return engine === "windows" ? t("engine.local") : engine;
  }

  $("eng-btn-windows").addEventListener("click", () => setEngine("windows"));
  $("eng-btn-wsl2").addEventListener("click", () => setEngine("wsl2"));

  // ---------------------------------------------------------------------------
  // System Telemetry & Files
  // ---------------------------------------------------------------------------

  function renderSystemTelemetry(data) {
    $("zao-version-pill").textContent = `v${data.windows.zao}`;

    if (data.gpu?.apple_mps === true) {
      $("pill-vram").textContent = t("gpu.mps");
    } else if (data.gpu?.available) {
      const usedGb = (data.gpu.vram_used_mib / 1024).toFixed(1);
      const totalGb = (data.gpu.vram_total_mib / 1024).toFixed(1);
      $("pill-vram").textContent = `${data.gpu.name} · ${usedGb} / ${totalGb} GB (${data.gpu.temp_c}°C)`;
    } else {
      $("pill-vram").textContent = t("gpu.none");
    }

    if (data.ram) {
      $("pill-ram").textContent = t("ram.pill", { avail: data.ram.avail_gb, total: data.ram.total_gb });
    }
  }

  async function refreshSystem(refreshWsl = false) {
    try {
      const data = await apiJson(`/api/system?refresh_wsl=${refreshWsl ? "true" : "false"}`);
      state.lastSystem = data;
      state.lastSystemOk = true;
      renderSystemTelemetry(data);

      const wslOk = Boolean(data.wsl2 && data.wsl2.available);
      $("dot-wsl2").className = `dot ${wslOk ? "ok" : "warn"}`;
      $("eng-btn-wsl2").disabled = !wslOk;
      if (!wslOk && state.engine === "wsl2") {
        setEngine("windows");
      }

      renderSystemTab(data);
      renderModelsDropdown(data.models || []);
    } catch (err) {
      state.lastSystemOk = false;
      $("pill-vram").textContent = t("gpu.disconnected");
    }
  }

  function renderSystemTab(data) {
    let gpuStr = t("system.gpu_none");
    if (data.gpu?.apple_mps === true) {
      gpuStr = t("gpu.mps");
    } else if (data.gpu?.available) {
      gpuStr = `${data.gpu.name} · ${data.gpu.vram_used_mib}/${data.gpu.vram_total_mib} MiB · ${t("system.driver")} ${data.gpu.driver}`;
    }
    const wslStr = data.wsl2?.available
      ? t("system.wsl_ok", { nv: data.wsl2.nvmolkit, zao: data.wsl2.zao })
      : t("system.wsl_no", { err: data.wsl2?.error ? tx(data.wsl2.error) : t("system.wsl_not_found") });
    const egStr = data.egmof?.binary_found
      ? t("system.egmof_ok", { models: data.egmof.models_ready ? t("system.egmof_models_ok") : t("system.egmof_models_no") })
      : t("system.egmof_no");

    $("system-cards-body").innerHTML = `
      <div class="sys-kv"><span>${escapeHtml(t("system.kv_gpu"))}</span><span>${escapeHtml(gpuStr)}</span></div>
      <div class="sys-kv"><span>${escapeHtml(t("system.kv_ram"))}</span><span>${escapeHtml(t("system.ram_val", { avail: data.ram.avail_gb, total: data.ram.total_gb, pct: data.ram.used_percent }))}</span></div>
      <div class="sys-kv"><span>${escapeHtml(t("system.kv_local"))}</span><span>${escapeHtml(t("system.local_val", { torch: data.windows.torch, cuda: data.windows.cuda_available, loaded: data.windows.model_loaded ? t("system.yes") : t("system.no") }))}</span></div>
      <div class="sys-kv"><span>${escapeHtml(t("system.kv_wsl"))}</span><span>${escapeHtml(wslStr)}</span></div>
      <div class="sys-kv"><span>${escapeHtml(t("system.kv_egmof"))}</span><span>${escapeHtml(egStr)}</span></div>
      <div class="sys-kv"><span>${escapeHtml(t("system.kv_hf"))}</span><span>${escapeHtml(data.windows.weights_cached ? t("system.hf_cached") : t("system.hf_uncached"))}</span></div>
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
              <td><a class="btn btn-secondary btn-sm" href="/api/download/models/${encodeURIComponent(m.filename)}" download>${escapeHtml(t("common.download"))}</a></td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="5" class="muted-text">${escapeHtml(t("system.no_models"))}</td></tr>`;

    const outputs = data.outputs || [];
    $("sys-outputs-tbody").innerHTML = outputs.length
      ? outputs
          .map(
            (f) => `<tr>
              <td class="mono-cell">${escapeHtml(f.name)}</td>
              <td>${f.size_kb} KB</td>
              <td>${escapeHtml(f.mtime)}</td>
              <td><a class="btn btn-secondary btn-sm" href="/api/download/outputs/${encodeURIComponent(f.name)}" download>${escapeHtml(t("common.download"))}</a></td>
            </tr>`
          )
          .join("")
      : `<tr><td colspan="4" class="muted-text">${escapeHtml(t("system.no_outputs"))}</td></tr>`;
  }

  function renderModelsDropdown(models) {
    const sel = $("pred-model-select");
    const prev = sel.value;
    if (!models.length) {
      sel.innerHTML = `<option value="">${escapeHtml(t("predict.no_models"))}</option>`;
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
      showToast(res.was_loaded ? t("toast.unloaded") : t("toast.no_model_loaded"));
      refreshSystem();
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("btn-shutdown").addEventListener("click", async () => {
    if (!confirm(t("confirm.shutdown"))) return;
    try {
      await apiJson("/api/shutdown", { method: "POST" });
      clearInterval(state.systemTimer);
      clearInterval(state.queueTimer);
      document.body.innerHTML = `
        <div style="display:flex;align-items:center;justify-content:center;height:100vh;background:var(--bg-canvas,#f6f8fa);font-family:var(--font-sans,'Segoe UI',sans-serif);">
          <div style="background:var(--bg-surface,#fff);border:1px solid var(--border-default,#dde3ea);border-radius:12px;padding:28px 36px;text-align:center;max-width:420px;">
            <h2 style="margin:0 0 8px;color:var(--text-primary,#111827);">${escapeHtml(t("shutdown.title"))}</h2>
            <p style="margin:0;color:var(--text-secondary,#556275);">${escapeHtml(t("shutdown.desc"))}</p>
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
  // Polling, cancellation & reload reattach helpers
  // ---------------------------------------------------------------------------

  const ACTIVE_JOBS_KEY = "zao_active_jobs";
  const POLL_BASE_MS = 600;
  const POLL_MAX_RETRIES = 6;
  const activePollers = {};
  const activeJobIds = {};
  const PHASE_KEYS = new Set([
    "queued",
    "starting",
    "loading_model",
    "encoding",
    "preparing",
    "fitting",
    "evaluating",
    "saving",
    "predicting",
    "encoding_query",
    "scoring",
    "clustering",
    "picking",
    "generating",
    "extracting",
    "building_cif",
    "running_wsl",
    "done",
    "cancelled",
  ]);

  function loadStoredActiveJobs() {
    try {
      const raw = sessionStorage.getItem(ACTIVE_JOBS_KEY);
      const parsed = raw ? JSON.parse(raw) : {};
      return parsed && typeof parsed === "object" ? parsed : {};
    } catch {
      return {};
    }
  }

  function saveActiveJob(slot, jobId) {
    if (!slot) return;
    activeJobIds[slot] = jobId;
    try {
      const map = loadStoredActiveJobs();
      if (jobId) map[slot] = jobId;
      else delete map[slot];
      sessionStorage.setItem(ACTIVE_JOBS_KEY, JSON.stringify(map));
    } catch {
      // sessionStorage unavailable
    }
  }

  function clearActiveJob(slot) {
    if (!slot) return;
    delete activeJobIds[slot];
    try {
      const map = loadStoredActiveJobs();
      delete map[slot];
      sessionStorage.setItem(ACTIVE_JOBS_KEY, JSON.stringify(map));
    } catch {
      // ignore
    }
  }

  function normalizeJobSlot(kind) {
    if (kind === "egmof_build_cif") return "egmof_cif";
    return kind;
  }

  function jobKindToTabBtnId(kind) {
    const slot = normalizeJobSlot(kind);
    const map = {
      encode: "tab-btn-encode",
      train: "tab-btn-train",
      predict: "tab-btn-train",
      search: "tab-btn-search",
      cluster: "tab-btn-cluster",
      egmof_generate: "tab-btn-egmof",
      egmof_cif: "tab-btn-egmof",
    };
    return map[slot] || "tab-btn-history";
  }

  function formatPhase(phase) {
    if (!phase) return "";
    return PHASE_KEYS.has(phase) ? t(`common.phase_${phase}`) : tx(phase);
  }

  function formatProgressCaption(progress, status) {
    if (status === "queued") return t("common.phase_queued");
    if (status === "cancelling") return t("common.cancelling");
    const prog = progress || {};
    const phaseText = formatPhase(prog.phase);
    if (prog.total > 0) {
      const pct = Math.round(Number(prog.percent) || 0);
      const base = t("common.progress_count", { pct, current: prog.current || 0, total: prog.total });
      return phaseText ? `${base} · ${phaseText}` : base;
    }
    if (prog.percent > 0) {
      const pct = Math.round(Number(prog.percent));
      return phaseText ? `${pct}% · ${phaseText}` : `${pct}%`;
    }
    return phaseText;
  }

  function updateProgressUI(metaEl, barEl, textEl, job) {
    if (!metaEl || !barEl || !textEl) return;
    const prog = job.progress || {};
    const status = job.status;
    const isActive = status === "queued" || status === "running" || status === "cancelling";
    const pct = Math.max(0, Math.min(100, Number(prog.percent) || 0));
    const indeterminate =
      (status === "running" || status === "cancelling") && (!prog.total || pct <= 0);
    metaEl.classList.remove("hidden");
    barEl.classList.toggle("indeterminate", indeterminate);
    barEl.style.width = `${status === "done" ? 100 : pct}%`;
    textEl.textContent = formatProgressCaption(prog, status);
    if (!isActive && status === "error" && pct === 0) {
      metaEl.classList.add("hidden");
    }
  }

  function applyJobBadge(badgeEl, status, queuePos, opts = {}) {
    if (!badgeEl) return;
    if (status === "queued") {
      badgeEl.className = "badge badge-warn";
      badgeEl.textContent = queuePos > 0 ? t("common.queued_pos", { pos: queuePos }) : t("common.queued");
    } else if (status === "running") {
      badgeEl.className = "badge badge-running";
      badgeEl.textContent = opts.runningLabel || t("common.running");
    } else if (status === "cancelling") {
      badgeEl.className = "badge badge-warn";
      badgeEl.textContent = t("common.cancelling");
    } else if (status === "done") {
      badgeEl.className = "badge badge-ok";
      badgeEl.textContent = opts.doneLabel || t("common.done");
    } else if (status === "cancelled") {
      badgeEl.className = "badge badge-warn";
      badgeEl.textContent = t("common.cancelled");
    } else if (status === "error") {
      badgeEl.className = "badge badge-err";
      badgeEl.textContent = t("common.failed");
    }
  }

  async function cancelJob(jobId, btnEl) {
    if (!jobId) return;
    if (btnEl) btnEl.disabled = true;
    try {
      await apiJson(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
      refreshQueue();
    } catch (err) {
      if (btnEl) btnEl.disabled = false;
      showToast(err.message, "error");
    }
  }

  function setPanelCancelButton(btnEl, jobId, status) {
    if (!btnEl) return;
    const show = Boolean(jobId) && (status === "queued" || status === "running" || status === "cancelling");
    btnEl.classList.toggle("hidden", !show);
    btnEl.disabled = status === "cancelling";
    btnEl.textContent = status === "cancelling" ? t("common.cancelling") : t("common.cancel_job");
  }

  function pollJob(jobId, opts) {
    const slot = opts.slot || null;
    if (slot && activePollers[slot]) {
      activePollers[slot].stop();
    }
    if (slot) {
      saveActiveJob(slot, jobId);
    }

    let stopped = false;
    let inFlight = false;
    let retryCount = 0;
    let timerId = null;

    const handle = {
      jobId,
      stop() {
        stopped = true;
        if (timerId !== null) {
          clearTimeout(timerId);
          timerId = null;
        }
        if (slot && activePollers[slot] === handle) {
          delete activePollers[slot];
        }
      },
    };
    if (slot) {
      activePollers[slot] = handle;
    }

    const schedule = (delayMs) => {
      if (stopped) return;
      timerId = setTimeout(tick, delayMs);
    };

    const applySnapshot = (job) => {
      if (opts.logEl && Array.isArray(job.logs) && job.logs.length > 0) {
        opts.logEl.textContent = job.logs.join("\n");
        opts.logEl.scrollTop = opts.logEl.scrollHeight;
      }
      if (opts.onStatus) {
        opts.onStatus(job.status, job);
      }
      applyJobBadge(opts.badgeEl, job.status, Number(job.queue_position) || 0, opts);
      updateProgressUI(opts.progressMetaEl, opts.progressBarEl, opts.progressTextEl, job);
      setPanelCancelButton(opts.cancelBtn, jobId, job.status);

      if (job.status === "done") {
        handle.stop();
        if (slot) clearActiveJob(slot);
        refreshSystem();
        refreshQueue();
        if (opts.onDone) opts.onDone(job.result, job);
        return true;
      }
      if (job.status === "error") {
        handle.stop();
        if (slot) clearActiveJob(slot);
        refreshSystem();
        refreshQueue();
        if (opts.onError) opts.onError(job.error || t("common.job_failed"), { cancelled: false, job });
        return true;
      }
      if (job.status === "cancelled") {
        handle.stop();
        if (slot) clearActiveJob(slot);
        refreshSystem();
        refreshQueue();
        if (opts.onError) opts.onError(job.error || t("common.job_cancelled"), { cancelled: true, job });
        return true;
      }
      return false;
    };

    const tick = async () => {
      if (stopped || inFlight) return;
      inFlight = true;
      try {
        const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
        retryCount = 0;
        if (stopped) return;
        const finished = applySnapshot(job);
        if (!finished) {
          schedule(POLL_BASE_MS);
        }
      } catch (err) {
        if (stopped) return;
        const isNotFound = err && err.status === 404;
        if (!isNotFound && retryCount < POLL_MAX_RETRIES) {
          retryCount += 1;
          if (opts.progressTextEl) {
            opts.progressTextEl.textContent = t("common.reconnecting", { n: retryCount, max: POLL_MAX_RETRIES });
          }
          const delay = Math.min(5000, Math.round(POLL_BASE_MS * Math.pow(1.6, retryCount)));
          schedule(delay);
        } else {
          handle.stop();
          if (slot) clearActiveJob(slot);
          setPanelCancelButton(opts.cancelBtn, null, "error");
          if (opts.onError) opts.onError(err.message, { cancelled: false, notFound: isNotFound });
        }
      } finally {
        inFlight = false;
      }
    };

    if (opts.initialJob) {
      const finished = applySnapshot(opts.initialJob);
      if (!finished) {
        schedule(POLL_BASE_MS);
      }
    } else {
      tick();
    }
    return handle;
  }

  // ---------------------------------------------------------------------------
  // Tab 1: Encode & Explore
  // ---------------------------------------------------------------------------

  function renderInspectResult(res) {
    state.lastInspect = res;
    const okCount = res.items.filter((x) => x.eligible).length;
    $("inspect-summary").textContent = t("encode.inspect_summary", {
      inspected: res.inspected,
      total: res.total_received,
      ok: okCount,
    });
    $("inspect-grid").innerHTML = res.items
      .map((item) => {
        const badgeCls = item.eligible ? "badge-ok" : "badge-err";
        const svgHtml = item.svg || `<span class="muted-text">${escapeHtml(t("common.cannot_draw"))}</span>`;
        const meta =
          item.mw !== null
            ? t("encode.inspect_meta", { mw: item.mw, atoms: item.atoms_with_h })
            : t("encode.invalid_smiles");
        return `
          <div class="mol-card">
            <div class="mol-svg-box">${svgHtml}</div>
            <div class="mol-title" title="${escapeHtml(item.name)}">${escapeHtml(item.name)}</div>
            <div class="mol-meta">${escapeHtml(meta)}</div>
            <div><span class="badge ${badgeCls}">${escapeHtml(tx(item.reason))}</span></div>
          </div>`;
      })
      .join("");
  }

  async function runInspect() {
    const { smiles, names } = parseSmilesLines($("encode-smiles-input").value);
    if (!smiles.length) {
      state.lastInspect = null;
      $("inspect-summary").textContent = t("encode.inspect_waiting");
      $("inspect-grid").innerHTML = `<div class="empty-state">${escapeHtml(t("encode.inspect_empty"))}</div>`;
      return;
    }
    try {
      const res = await apiJson("/api/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ smiles, names }),
      });
      renderInspectResult(res);
    } catch (err) {
      $("inspect-summary").textContent = t("encode.inspect_err", { msg: err.message });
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
      state.lastEncodeCsvInfo = { fileName: file.name, rowCount: data.row_count };
      $("encode-csv-info").textContent = t("encode.csv_loaded", { name: file.name, rows: data.row_count });
      $("encode-csv-smiles-col").innerHTML = data.columns.map((c) => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join("");
      $("encode-csv-smiles-col").value = data.smiles_col;
      const nameOpts = [`<option value="">${escapeHtml(t("encode.auto_number"))}</option>`].concat(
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
    showToast(t("encode.toast_imported", { n: lines.length }));
  });

  function attachEncodeJob(jobId, initialJob = null) {
    const btn = $("btn-run-encode");
    btn.disabled = true;
    $("encode-progress-card").classList.remove("hidden");
    $("encode-results").classList.add("hidden");
    pollJob(jobId, {
      slot: "encode",
      logEl: $("encode-log-box"),
      badgeEl: $("encode-status-badge"),
      cancelBtn: $("btn-cancel-encode"),
      progressMetaEl: $("encode-progress-meta"),
      progressBarEl: $("encode-progress-bar"),
      progressTextEl: $("encode-progress-text"),
      initialJob,
      onStatus: (status, job) => {
        state.lastEncodeStatus = status;
        state.lastEncodeQueuePos = job.queue_position || 0;
      },
      onDone: (res) => {
        btn.disabled = false;
        state.lastEncodeStatus = "done";
        renderEncodeResults(res);
        showToast(t("encode.toast_done", { valid: res.valid_count, total: res.total_count }));
      },
      onError: (errMsg, info) => {
        btn.disabled = false;
        const cancelled = Boolean(info && info.cancelled);
        state.lastEncodeStatus = cancelled ? "cancelled" : "error";
        showToast(errMsg, cancelled ? "info" : "error");
      },
    });
  }

  $("btn-cancel-encode").addEventListener("click", () => cancelJob(activeJobIds.encode, $("btn-cancel-encode")));

  $("btn-run-encode").addEventListener("click", async () => {
    const { smiles, names } = parseSmilesLines($("encode-smiles-input").value);
    if (!smiles.length) {
      showToast(t("encode.toast_no_smiles"), "error");
      return;
    }

    const btn = $("btn-run-encode");
    btn.disabled = true;
    state.lastEncodeStatus = "queued";
    $("encode-progress-card").classList.remove("hidden");
    $("encode-results").classList.add("hidden");
    applyJobBadge($("encode-status-badge"), "queued", 0);
    $("encode-log-box").textContent = t("encode.submitting");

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
      refreshQueue();
      attachEncodeJob(job_id);
    } catch (err) {
      btn.disabled = false;
      state.lastEncodeStatus = "error";
      applyJobBadge($("encode-status-badge"), "error", 0);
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
        const st = r.ok ? `<span class="badge badge-ok">${escapeHtml(t("common.success"))}</span>` : `<span class="badge badge-err">NaN</span>`;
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
      wrap.innerHTML = `<div class="muted-text">${escapeHtml(t("encode.heatmap_empty"))}</div>`;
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
      wrap.innerHTML = `<div class="muted-text">${escapeHtml(t("encode.pca_empty"))}</div>`;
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
    state.lastTrainDatasetInfo = { mode: "esol", count: rows.length };
    $("train-dataset-status").textContent = t("train.esol_loaded", { n: rows.length });
    showToast(t("train.esol_toast"));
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
      state.lastTrainDatasetInfo = { mode: "csv_loaded", fileName: file.name, rowCount: data.row_count };
      $("train-dataset-status").textContent = t("train.csv_loaded", { name: file.name, rows: data.row_count });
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
    state.lastTrainDatasetInfo = { mode: "ready", count: smiles.length, sCol, tCol };
    $("train-dataset-status").textContent = t("train.data_ready", { n: smiles.length, sCol, tCol });
    showToast(t("train.data_ready_toast", { n: smiles.length }));
  });

  function attachTrainJob(jobId, initialJob = null) {
    const btn = $("btn-run-train");
    btn.disabled = true;
    $("train-progress-wrap").classList.remove("hidden");
    $("train-results").classList.add("hidden");
    pollJob(jobId, {
      slot: "train",
      logEl: $("train-log-box"),
      badgeEl: $("train-status-badge"),
      cancelBtn: $("btn-cancel-train"),
      progressMetaEl: $("train-progress-meta"),
      progressBarEl: $("train-progress-bar"),
      progressTextEl: $("train-progress-text"),
      runningLabel: t("train.status_training"),
      doneLabel: t("train.status_done"),
      initialJob,
      onStatus: (status, job) => {
        state.lastTrainStatus = status;
        state.lastTrainQueuePos = job.queue_position || 0;
      },
      onDone: (res) => {
        btn.disabled = false;
        state.lastTrainStatus = "done";
        renderTrainResults(res);
        showToast(t("train.toast_saved", { name: res.model_name }));
      },
      onError: (errMsg, info) => {
        btn.disabled = false;
        const cancelled = Boolean(info && info.cancelled);
        state.lastTrainStatus = cancelled ? "cancelled" : "error";
        showToast(errMsg, cancelled ? "info" : "error");
      },
    });
  }

  $("btn-cancel-train").addEventListener("click", () => cancelJob(activeJobIds.train, $("btn-cancel-train")));

  $("btn-run-train").addEventListener("click", async () => {
    if (!state.trainDataset || !state.trainDataset.smiles.length) {
      showToast(t("train.toast_need_data"), "error");
      return;
    }
    const btn = $("btn-run-train");
    btn.disabled = true;
    state.lastTrainStatus = "queued";
    $("train-progress-wrap").classList.remove("hidden");
    $("train-results").classList.add("hidden");
    applyJobBadge($("train-status-badge"), "queued", 0);
    $("train-log-box").textContent = t("train.log_start");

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
      refreshQueue();
      attachTrainJob(job_id);
    } catch (err) {
      btn.disabled = false;
      state.lastTrainStatus = "error";
      applyJobBadge($("train-status-badge"), "error", 0);
      showToast(err.message, "error");
    }
  });

  function renderTrainResults(res) {
    state.lastTrainResult = res;
    $("train-results").classList.remove("hidden");
    const metricItems = [
      `<div class="metric-box"><span class="metric-label">${escapeHtml(t("train.metric_elapsed"))}</span><strong>${res.elapsed_sec}s</strong></div>`,
      `<div class="metric-box"><span class="metric-label">CV (SVM / LGB)</span><strong>${res.cv_scores?.kernel ?? "-"} / ${res.cv_scores?.trees ?? "-"}</strong></div>`,
    ];
    Object.entries(res.metrics || {}).forEach(([k, v]) => {
      metricItems.push(`<div class="metric-box"><span class="metric-label">${escapeHtml(k.toUpperCase())}</span><strong>${v}</strong></div>`);
    });
    $("train-metrics-strip").innerHTML = metricItems.join("");

    const blockLines = Object.entries(res.blocks || {}).map(([learner, list]) =>
      t("train.blocks_selected", {
        learner: escapeHtml(learner),
        blocks: list.map((b) => `<code>${escapeHtml(b)}</code>`).join(" "),
      })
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
            `<circle cx="${mx(p.actual).toFixed(1)}" cy="${my(p.predicted).toFixed(1)}" r="4.5" class="chart-dot soft"><title>${escapeHtml(t("train.parity_tip", { actual: p.actual.toFixed(2), pred: p.predicted.toFixed(2) }))}</title></circle>`
        )
        .join("");

      wrap.innerHTML = `
        <svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">
          <rect x="${pad}" y="${pad}" width="${w - pad * 2}" height="${h - pad * 2}" rx="10" class="chart-frame"></rect>
          <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${pad}" class="chart-guide" stroke-dasharray="4 4"></line>
          <text x="${w / 2}" y="${h - 10}" text-anchor="middle" font-size="11" class="chart-label">${escapeHtml(t("train.parity_x"))}</text>
          <text x="14" y="${h / 2}" text-anchor="middle" transform="rotate(-90 14 ${h / 2})" font-size="11" class="chart-label">${escapeHtml(t("train.parity_y"))}</text>
          ${dots}
        </svg>`;
    } else {
      wrap.innerHTML = `<div class="muted-text">${escapeHtml(t("train.clf_done"))}</div>`;
    }
  }

  function renderPredictResults(res) {
    state.lastPredictResult = res;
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
  }

  function attachPredictJob(jobId, initialJob = null) {
    const btn = $("btn-run-predict");
    btn.disabled = true;
    $("pred-progress-wrap").classList.remove("hidden");
    $("pred-results").classList.add("hidden");
    pollJob(jobId, {
      slot: "predict",
      logEl: $("pred-log-box"),
      badgeEl: $("pred-status-badge"),
      cancelBtn: $("btn-cancel-predict"),
      progressMetaEl: $("pred-progress-meta"),
      progressBarEl: $("pred-progress-bar"),
      progressTextEl: $("pred-progress-text"),
      initialJob,
      onStatus: (status, job) => {
        state.lastPredictStatus = status;
        state.lastPredictQueuePos = job.queue_position || 0;
      },
      onDone: (res) => {
        btn.disabled = false;
        state.lastPredictStatus = "done";
        renderPredictResults(res);
        showToast(t("predict.toast_done", { sec: res.elapsed_sec }));
      },
      onError: (errMsg, info) => {
        btn.disabled = false;
        const cancelled = Boolean(info && info.cancelled);
        state.lastPredictStatus = cancelled ? "cancelled" : "error";
        showToast(errMsg, cancelled ? "info" : "error");
      },
    });
  }

  $("btn-cancel-predict").addEventListener("click", () => cancelJob(activeJobIds.predict, $("btn-cancel-predict")));

  $("btn-run-predict").addEventListener("click", async () => {
    const modelName = $("pred-model-select").value;
    if (!modelName) {
      showToast(t("predict.toast_need_model"), "error");
      return;
    }
    const { smiles, names } = parseSmilesLines($("pred-smiles-input").value);
    if (!smiles.length) {
      showToast(t("predict.toast_need_smiles"), "error");
      return;
    }
    const btn = $("btn-run-predict");
    btn.disabled = true;
    state.lastPredictStatus = "queued";
    $("pred-progress-wrap").classList.remove("hidden");
    $("pred-results").classList.add("hidden");
    applyJobBadge($("pred-status-badge"), "queued", 0);
    $("pred-log-box").textContent = t("predict.log_loading");

    try {
      const { job_id } = await apiJson("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model_name: modelName, smiles, names }),
      });
      refreshQueue();
      attachPredictJob(job_id);
    } catch (err) {
      btn.disabled = false;
      state.lastPredictStatus = "error";
      applyJobBadge($("pred-status-badge"), "error", 0);
      showToast(err.message, "error");
    }
  });

  // ---------------------------------------------------------------------------
  // Tab 3: Scaffold Split
  // ---------------------------------------------------------------------------

  function updateScaffoldParamLabel() {
    const isKfold = $("scaf-mode").value === "kfold";
    $("scaf-param-label").textContent = isKfold ? t("scaffold.param_folds") : t("scaffold.param_ratio");
  }

  $("scaf-mode").addEventListener("change", () => {
    const isKfold = $("scaf-mode").value === "kfold";
    updateScaffoldParamLabel();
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
    showToast(t("scaffold.preset_toast"));
  });

  function renderScaffoldResults(res) {
    state.lastScaffoldResult = res;
    $("scaffold-results").classList.remove("hidden");
    $("scaf-stat-total").textContent = String(res.total_molecules);
    $("scaf-stat-unique").textContent = String(res.unique_scaffolds);
    $("scaf-stat-max").textContent = t("scaffold.max_val", { cnt: res.max_cluster_count, pct: res.max_cluster_pct });
    $("dl-scaf-csv").href = `/api/download/outputs/${encodeURIComponent(res.output_csv_name)}`;

    $("scaffold-svg-grid").innerHTML = res.top_scaffolds
      .map(
        (s) => `
        <div class="mol-card">
          <div class="mol-svg-box">${s.svg || `<span class="muted-text">${escapeHtml(t("scaffold.acyclic"))}</span>`}</div>
          <div class="mol-title" title="${escapeHtml(tx(s.label))}">${escapeHtml(tx(s.label))}</div>
          <div class="mol-meta">${escapeHtml(t("scaffold.mol_count", { cnt: s.count }))}</div>
        </div>`
      )
      .join("");

    $("scaffold-result-tbody").innerHTML = res.rows
      .map(
        (r) => `<tr>
          <td>${r.index + 1}</td>
          <td>${escapeHtml(r.name)}</td>
          <td class="mono-cell">${escapeHtml(r.smiles)}</td>
          <td class="mono-cell">${escapeHtml(tx(r.scaffold))}</td>
          <td><span class="badge badge-ok">${escapeHtml(r.split)}</span></td>
        </tr>`
      )
      .join("");
  }

  $("btn-run-scaffold").addEventListener("click", async () => {
    const { smiles, names } = parseSmilesLines($("scaffold-smiles-input").value);
    if (!smiles.length) {
      showToast(t("scaffold.toast_no_smiles"), "error");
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
      renderScaffoldResults(res);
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
    $("egmof-catalog-pill").textContent = t("egmof.catalog_pill", { count: status.catalog_organic_count ?? 0 });

    $("egmof-pill-bin").textContent = status.binary_found
      ? t("egmof.bin_ready", { ver: status.binary_version || "CLI" })
      : t("egmof.bin_missing");
    $("egmof-pill-models").textContent = status.models_ready
      ? t("egmof.models_ready", { rf: status.has_rf_model ? " (+RF)" : "" })
      : t("egmof.models_missing", { n: (status.missing_model_files || []).length });
    $("egmof-pill-selfies").textContent = status.selfies_installed
      ? t("egmof.selfies_ok")
      : t("egmof.selfies_no");
    $("egmof-pill-cif").textContent = status.cif_builder_ready
      ? t("egmof.cif_ok")
      : t("egmof.cif_no");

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
      status.binary_found && status.models_ready ? t("egmof.gen_title_ok") : t("egmof.gen_title_no");

    $("btn-egmof-build-cif").disabled = !status.cif_builder_ready;
    $("btn-egmof-build-cif").title = status.cif_builder_ready ? t("egmof.cif_title_ok") : t("egmof.cif_title_no");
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
    showToast(t("egmof.toast_refreshed"));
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
      showToast(t("egmof.toast_saved"));
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  function renderEgmofMofs(mofs, metrics = null, mofCsvName = null) {
    state.egmofMofs = mofs || [];
    state.lastEgmofMetrics = metrics;
    state.egmofMofCsvName = mofCsvName;
    if (!state.egmofMofs.length) {
      $("egmof-mof-results").classList.add("hidden");
      return;
    }
    $("egmof-mof-results").classList.remove("hidden");

    const metricBoxes = [
      `<div class="metric-box"><span class="metric-label">${escapeHtml(t("egmof.metric_mofs"))}</span><strong>${state.egmofMofs.length}</strong></div>`,
    ];
    if (metrics && metrics.total_gen_sec !== undefined) {
      metricBoxes.push(`<div class="metric-box"><span class="metric-label">${escapeHtml(t("egmof.metric_gen_sec"))}</span><strong>${metrics.total_gen_sec}s</strong></div>`);
    }
    if (metrics && metrics.passed !== undefined) {
      metricBoxes.push(`<div class="metric-box"><span class="metric-label">${escapeHtml(t("egmof.metric_wmse"))}</span><strong>${metrics.passed} / ${metrics.total}</strong></div>`);
    }
    if (metrics && metrics.pred_mean !== undefined) {
      metricBoxes.push(`<div class="metric-box"><span class="metric-label">${escapeHtml(t("egmof.metric_pred_mean"))}</span><strong>${metrics.pred_mean} ± ${metrics.pred_std}</strong></div>`);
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
        showToast(t("egmof.toast_extract_err", { n: data.errors.length, err: tx(data.errors[0].error) }), "error");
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
        return `<span class="badge badge-ok" title="${escapeHtml(t("egmof.cap_high_title"))}">${escapeHtml(t("egmof.cap_high"))}</span>`;
      }
      if (item.cap_confidence === "low" || item.cap_confidence === "unknown") {
        const label = item.cap_confidence === "low" ? t("egmof.cap_low") : t("egmof.cap_unknown");
        return `<span class="badge badge-warn" title="${escapeHtml(tx(item.cap_note || ""))}">${escapeHtml(label)}</span>`;
      }
      return "";
    };

    $("egmof-linker-grid").innerHTML = linkers
      .map((item) => {
        const insp = item.inspection || {};
        const svgHtml = insp.svg || `<span class="muted-text">${escapeHtml(t("common.cannot_draw"))}</span>`;
        const srcBadge = item.is_novel
          ? `<span class="badge badge-info">${escapeHtml(t("egmof.badge_novel"))}</span>`
          : `<span class="badge badge-running">${escapeHtml(t("egmof.badge_known"))}</span>`;
        const zaoBadge = insp.eligible
          ? `<span class="badge badge-ok">${escapeHtml(t("egmof.badge_zao_ok"))}</span>`
          : `<span class="badge badge-warn">${escapeHtml(tx(insp.reason || "") || t("egmof.badge_unverified"))}</span>`;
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
        const srcLabel = item.is_novel
          ? `<span class="badge badge-info">${escapeHtml(t("egmof.badge_novel"))}</span>`
          : `<span class="badge badge-running">${escapeHtml(t("egmof.badge_known"))}</span>`;
        const zaoLabel = insp.eligible
          ? `<span class="badge badge-ok">${escapeHtml(t("egmof.badge_pass_mw", { mw: insp.mw ?? "-" }))}</span>`
          : `<span class="badge badge-warn">${escapeHtml(tx(insp.reason || "") || t("egmof.badge_fail"))}</span>`;
        const topSrc = (item.source_mofs || [])[0];
        const provTxt = topSrc
          ? t("egmof.prov_fmt", {
              cnt: item.mof_count,
              fn: topSrc.filename,
              wmse: topSrc.wmse !== null ? `, WMSE=${topSrc.wmse.toFixed(3)}` : "",
              pred: topSrc.pred_value !== null ? `, pred=${topSrc.pred_value.toFixed(2)}` : "",
            })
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
      showToast(t("egmof.toast_need_mofs"), "error");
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
        t("egmof.toast_extracted", {
          unique: data.summary.unique_linkers,
          eligible: data.summary.zao_eligible_count,
        })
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
  $("btn-cancel-egmof-gen").addEventListener("click", () =>
    cancelJob(activeJobIds.egmof_generate, $("btn-cancel-egmof-gen"))
  );
  $("btn-cancel-egmof-cif").addEventListener("click", () =>
    cancelJob(activeJobIds.egmof_cif, $("btn-cancel-egmof-cif"))
  );

  function attachEgmofGenJob(jobId, initialJob = null) {
    const btn = $("btn-run-egmof-gen");
    btn.disabled = true;
    $("egmof-gen-progress-wrap").classList.remove("hidden");
    pollJob(jobId, {
      slot: "egmof_generate",
      logEl: $("egmof-gen-log-box"),
      badgeEl: $("egmof-gen-status-badge"),
      cancelBtn: $("btn-cancel-egmof-gen"),
      initialJob,
      onStatus: (status, job) => {
        state.lastEgmofGenStatus = status;
        state.lastEgmofGenQueuePos = job.queue_position || 0;
      },
      onDone: (res) => {
        btn.disabled = false;
        state.lastEgmofGenStatus = "done";
        $("egmof-mof-input").value = formatMofTextarea(res.raw_mofs || []);
        renderEgmofExtraction(res, res.metrics || null, res.mof_csv_name || null);
        showToast(
          t("egmof.toast_gen_done", {
            mofs: res.mofs_count,
            linkers: res.summary?.unique_linkers ?? 0,
          })
        );
      },
      onError: (errMsg, info) => {
        btn.disabled = false;
        const cancelled = Boolean(info && info.cancelled);
        state.lastEgmofGenStatus = cancelled ? "cancelled" : "error";
        showToast(errMsg, cancelled ? "info" : "error");
      },
    });
  }

  function attachEgmofCifJob(jobId, initialJob = null) {
    const btn = $("btn-egmof-build-cif");
    btn.disabled = true;
    $("egmof-cif-progress-wrap").classList.remove("hidden");
    pollJob(jobId, {
      slot: "egmof_cif",
      logEl: $("egmof-cif-log-box"),
      cancelBtn: $("btn-cancel-egmof-cif"),
      initialJob,
      onDone: (res) => {
        btn.disabled = false;
        $("dl-egmof-cif-zip").href = `/api/download/outputs/${encodeURIComponent(res.zip_filename)}`;
        $("dl-egmof-cif-zip").classList.remove("hidden");
        showToast(t("egmof.toast_cif_done", { ok: res.success_count, req: res.requested_count }));
      },
      onError: (errMsg, info) => {
        btn.disabled = false;
        showToast(errMsg, info && info.cancelled ? "info" : "error");
      },
    });
  }

  $("btn-run-egmof-gen").addEventListener("click", async () => {
    const btn = $("btn-run-egmof-gen");
    btn.disabled = true;
    state.lastEgmofGenStatus = "queued";
    $("egmof-gen-progress-wrap").classList.remove("hidden");
    applyJobBadge($("egmof-gen-status-badge"), "queued", 0);
    $("egmof-gen-log-box").textContent = t("egmof.gen_log_prep");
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
      refreshQueue();
      attachEgmofGenJob(job_id);
    } catch (err) {
      btn.disabled = false;
      state.lastEgmofGenStatus = "error";
      applyJobBadge($("egmof-gen-status-badge"), "error", 0);
      showToast(err.message, "error");
    }
  });

  $("btn-egmof-build-cif").addEventListener("click", async () => {
    const selected = Array.from(document.querySelectorAll(".egmof-mof-check:checked")).map(
      (cb) => cb.getAttribute("data-filename")
    ).filter(Boolean);
    if (!selected.length) {
      showToast(t("egmof.toast_need_cif_sel"), "error");
      return;
    }

    const btn = $("btn-egmof-build-cif");
    btn.disabled = true;
    $("egmof-cif-progress-wrap").classList.remove("hidden");
    $("egmof-cif-log-box").textContent = t("egmof.cif_log_start", { n: selected.length });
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
      refreshQueue();
      attachEgmofCifJob(job_id);
    } catch (err) {
      btn.disabled = false;
      showToast(err.message, "error");
    }
  });

  function sendLinkersToZao(targetMode) {
    const linkers = state.egmofExtracted?.linkers || [];
    if (!linkers.length) {
      showToast(t("egmof.toast_need_extract"), "error");
      return;
    }
    const onlyEligible = $("egmof-only-eligible").checked;
    const filtered = onlyEligible
      ? linkers.filter((item) => item.inspection?.eligible)
      : linkers;
    if (!filtered.length) {
      showToast(t("egmof.toast_none_eligible"), "error");
      return;
    }
    const lines = filtered.map((item) => `${item.linker_id},${item.capped_smiles}`).join("\n");

    if (targetMode === "encode") {
      $("encode-smiles-input").value = lines;
      $("encode-csv-mapper").classList.add("hidden");
      $("enc-prefix").value = "egmof_linkers_zao";
      activateTab("tab-btn-encode");
      runInspect();
      showToast(t("egmof.toast_sent_encode", { n: filtered.length }));
    } else if (targetMode === "predict") {
      $("pred-smiles-input").value = lines;
      activateTab("tab-btn-train");
      showToast(t("egmof.toast_sent_predict", { n: filtered.length }));
    } else if (targetMode === "scaffold") {
      $("scaffold-smiles-input").value = lines;
      activateTab("tab-btn-scaffold");
      showToast(t("egmof.toast_sent_scaffold", { n: filtered.length }));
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
    return lib.usable
      ? t("search.lib_option_ok", { stem: lib.stem, n })
      : t("search.lib_option_bad", { stem: lib.stem, reason: tx(lib.reason) });
  }

  function renderLibraryDropdowns(selectedStem) {
    for (const selId of ["search-library", "cluster-library"]) {
      const sel = $(selId);
      const keep = selectedStem || sel.value;
      if (!state.libraries || !state.libraries.length) {
        sel.innerHTML = `<option value="">${escapeHtml(t("search.lib_empty"))}</option>`;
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
  }

  async function loadLibraries(selectedStem) {
    let data;
    try {
      data = await apiJson("/api/libraries");
    } catch (err) {
      showToast(t("search.err_read_libs", { msg: err.message }), "error");
      return;
    }
    state.libraries = data.libraries || [];
    renderLibraryDropdowns(selectedStem);
    await loadLibraryMolecules();
  }

  function updateLibraryMeta(prefix) {
    const stem = $(`${prefix}-library`).value;
    const lib = (state.libraries || []).find((l) => l.stem === stem);
    $(`${prefix}-library-meta`).textContent = lib
      ? t("search.lib_meta", { n: lib.n_molecules, dim: lib.dim, size: lib.size_kb, mtime: lib.mtime })
      : "";
  }

  function renderLibraryMolecules(data) {
    state.lastLibraryMolecules = data;
    const sel = $("search-query-index");
    const prev = sel.value;
    sel.innerHTML = data.molecules
      .map(
        (m) =>
          `<option value="${m.index}" ${m.ok ? "" : "disabled"}>#${m.index + 1}  ${escapeHtml(m.name)}${m.ok ? "" : escapeHtml(t("search.mol_failed"))}</option>`
      )
      .join("");
    if (prev && data.molecules.some((m) => String(m.index) === prev && m.ok)) {
      sel.value = prev;
    }
  }

  async function loadLibraryMolecules() {
    const stem = $("search-library").value;
    const sel = $("search-query-index");
    if (!stem) {
      state.lastLibraryMolecules = null;
      sel.innerHTML = "";
      return;
    }
    try {
      const data = await apiJson(`/api/libraries/${encodeURIComponent(stem)}/molecules`);
      renderLibraryMolecules(data);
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

  function updateSearchMinScoreVal() {
    const v = Number($("search-min-score").value);
    $("search-min-score-val").textContent = v < 0 ? t("search.min_score_any") : `≥ ${v.toFixed(2)}`;
  }

  $("search-mode-lib").addEventListener("click", () => setSearchMode("library"));
  $("search-mode-new").addEventListener("click", () => setSearchMode("new"));
  $("search-library").addEventListener("change", () => {
    updateLibraryMeta("search");
    loadLibraryMolecules();
  });
  $("cluster-library").addEventListener("change", () => updateLibraryMeta("cluster"));
  $("btn-refresh-libraries").addEventListener("click", () => loadLibraries());

  $("search-min-score").addEventListener("input", updateSearchMinScoreVal);

  function hitCard(h, opts = {}) {
    const pct = Math.max(0, Math.min(1, Number(h.score))) * 100;
    const plate = h.svg
      ? h.svg
      : `<span class="muted-text">${escapeHtml(h.smiles ? t("search.not_rendered") : t("search.no_struct"))}</span>`;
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
    state.lastSearchResult = res;
    $("search-results").classList.remove("hidden");
    $("search-query-strip").innerHTML = `
      <div class="paper-plate">${res.query_svg || ""}</div>
      <div>
        <div class="eyebrow">${escapeHtml(res.query_is_new ? t("search.query_new_tag") : t("search.query_lib_tag"))}</div>
        <div class="q-title">${escapeHtml(res.query_label)}</div>
        <div class="muted-text" style="margin-top:4px;">${escapeHtml(t("search.result_summary", { lib: res.library, size: res.library_size, returned: res.returned }))}</div>
      </div>`;
    $("search-result-meta").textContent = res.top_score !== null ? t("search.top_score", { score: fmtScore(res.top_score) }) : "";
    $("search-hit-grid").innerHTML = res.hits.length
      ? res.hits.map((h) => hitCard(h)).join("")
      : `<div class="empty-state">${escapeHtml(t("search.no_hits"))}</div>`;
    const dl = $("dl-search-csv");
    if (res.output_csv_name) {
      dl.href = `/api/download/outputs/${encodeURIComponent(res.output_csv_name)}`;
      dl.classList.remove("hidden");
    } else {
      dl.classList.add("hidden");
    }
  }

  function attachSearchJob(jobId, initialJob = null) {
    const btn = $("btn-run-search");
    btn.disabled = true;
    $("search-progress-card").classList.remove("hidden");
    pollJob(jobId, {
      slot: "search",
      logEl: $("search-log-box"),
      badgeEl: $("search-status-badge"),
      cancelBtn: $("btn-cancel-search"),
      progressMetaEl: $("search-progress-meta"),
      progressBarEl: $("search-progress-bar"),
      progressTextEl: $("search-progress-text"),
      doneLabel: t("common.complete"),
      initialJob,
      onStatus: (status, job) => {
        state.lastSearchStatus = status;
        state.lastSearchQueuePos = job.queue_position || 0;
      },
      onDone: (res) => {
        btn.disabled = false;
        state.lastSearchStatus = "done";
        renderSearchResults(res);
      },
      onError: (msg, info) => {
        btn.disabled = false;
        const cancelled = Boolean(info && info.cancelled);
        state.lastSearchStatus = cancelled ? "cancelled" : "error";
        showToast(msg, cancelled ? "info" : "error");
      },
    });
  }

  $("btn-cancel-search").addEventListener("click", () => cancelJob(activeJobIds.search, $("btn-cancel-search")));

  $("btn-run-search").addEventListener("click", async () => {
    const library = $("search-library").value;
    if (!library) {
      showToast(t("search.toast_no_lib"), "error");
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
        showToast(t("search.toast_no_smi"), "error");
        return;
      }
      payload.query_smiles = smi;
    } else {
      payload.query_index = Number($("search-query-index").value);
    }
    if (payload.min_score < 0) payload.min_score = -1;

    const btn = $("btn-run-search");
    btn.disabled = true;
    state.lastSearchStatus = "queued";
    $("search-progress-card").classList.remove("hidden");
    applyJobBadge($("search-status-badge"), "queued", 0);
    $("search-log-box").textContent = t("common.loading");
    try {
      const { job_id } = await apiJson("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      refreshQueue();
      attachSearchJob(job_id);
    } catch (err) {
      btn.disabled = false;
      state.lastSearchStatus = "error";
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
    return id < CAT_SLOTS
      ? t("cluster.name", { num: id + 1 })
      : t("cluster.name_other", { num: id + 1 });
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
      <svg class="scatter-svg" width="100%" viewBox="0 0 ${w} ${h}" role="img" aria-label="${escapeHtml(t("cluster.scatter_aria"))}">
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
        showTip(e, `<b>${escapeHtml(p.name)}</b><br><small>${escapeHtml(clusterName(p.c))}</small>`);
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
      .map((id) => `<button type="button" data-c="${id}"><span class="swatch" style="background:${catVar(id)}"></span>${escapeHtml(t("cluster.name", { num: id + 1 }))} <small class="muted-text">${sizes[id]}</small></button>`)
      .join("");
    if (otherIds.length) {
      const n = otherIds.reduce((s, id) => s + sizes[id], 0);
      legend += `<button type="button" data-c="other"><span class="swatch" style="background:var(--cat-other)"></span>${escapeHtml(t("cluster.legend_other", { count: otherIds.length }))} <small class="muted-text">${n}</small></button>`;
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
    state.lastClusterResult = res;
    $("cluster-results").classList.remove("hidden");
    $("res-cl-n").textContent = res.n_molecules < res.library_size ? `${res.n_molecules} / ${res.library_size}` : res.n_molecules;
    $("res-cl-k").textContent = res.clusters.length;
    $("res-cl-sil").textContent = res.silhouette === null ? "n/a" : res.silhouette.toFixed(3);
    $("res-cl-sil").title = res.silhouette === null ? t("cluster.sil_na_title") : t("cluster.sil_ok_title");
    $("res-cl-spread").textContent = res.pick_spread?.min_distance === null ? "-" : res.pick_spread.min_distance.toFixed(3);

    renderClusterScatter(res);

    $("cluster-list").innerHTML = res.clusters
      .map((c) => {
        const rep = c.representative;
        return `
          <div class="cluster-row" data-c="${c.id}">
            <div class="paper-plate">${rep?.svg || ""}</div>
            <div style="min-width:0;">
              <div class="c-head"><span class="swatch" style="background:${catVar(c.id)}"></span>${escapeHtml(clusterName(c.id))}<span class="muted-text" style="font-weight:400;">${escapeHtml(t("cluster.row_size", { size: c.size, pct: (c.share * 100).toFixed(1) }))}</span></div>
              <div class="c-sub" title="${escapeHtml(rep?.smiles || "")}">${escapeHtml(t("cluster.row_rep", { name: rep?.name || "-", sim: fmtScore(c.mean_similarity) }))}</div>
              <div class="share-bar"><span style="width:${(c.share * 100).toFixed(1)}%;background:${catVar(c.id)}"></span></div>
            </div>
          </div>`;
      })
      .join("");

    $("cluster-pick-meta").textContent = t("cluster.pick_meta", {
      n: res.n_picked,
      min: fmtScore(res.pick_spread?.min_distance),
      mean: fmtScore(res.pick_spread?.mean_distance),
    });
    $("cluster-pick-grid").innerHTML = res.picked
      .map((p) => hitCard(p, { hideScore: true, extra: `<span class="swatch" style="display:inline-block;vertical-align:-1px;background:${catVar(p.cluster)}"></span> ${escapeHtml(clusterName(p.cluster))}` }))
      .join("");

    const dl = $("dl-cluster-csv");
    if (res.output_csv_name) {
      dl.href = `/api/download/outputs/${encodeURIComponent(res.output_csv_name)}`;
      dl.classList.remove("hidden");
    } else {
      dl.classList.add("hidden");
    }
  }

  function attachClusterJob(jobId, initialJob = null) {
    const btn = $("btn-run-cluster");
    btn.disabled = true;
    $("cluster-progress-card").classList.remove("hidden");
    pollJob(jobId, {
      slot: "cluster",
      logEl: $("cluster-log-box"),
      badgeEl: $("cluster-status-badge"),
      cancelBtn: $("btn-cancel-cluster"),
      progressMetaEl: $("cluster-progress-meta"),
      progressBarEl: $("cluster-progress-bar"),
      progressTextEl: $("cluster-progress-text"),
      doneLabel: t("common.complete"),
      initialJob,
      onStatus: (status, job) => {
        state.lastClusterStatus = status;
        state.lastClusterQueuePos = job.queue_position || 0;
      },
      onDone: (res) => {
        btn.disabled = false;
        state.lastClusterStatus = "done";
        renderClusterResults(res);
      },
      onError: (msg, info) => {
        btn.disabled = false;
        const cancelled = Boolean(info && info.cancelled);
        state.lastClusterStatus = cancelled ? "cancelled" : "error";
        showToast(msg, cancelled ? "info" : "error");
      },
    });
  }

  $("btn-cancel-cluster").addEventListener("click", () => cancelJob(activeJobIds.cluster, $("btn-cancel-cluster")));

  $("btn-run-cluster").addEventListener("click", async () => {
    const library = $("cluster-library").value;
    if (!library) {
      showToast(t("cluster.toast_no_lib"), "error");
      return;
    }
    const btn = $("btn-run-cluster");
    btn.disabled = true;
    state.lastClusterStatus = "queued";
    $("cluster-progress-card").classList.remove("hidden");
    applyJobBadge($("cluster-status-badge"), "queued", 0);
    $("cluster-log-box").textContent = t("common.loading");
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
      refreshQueue();
      attachClusterJob(job_id);
    } catch (err) {
      btn.disabled = false;
      state.lastClusterStatus = "error";
      $("cluster-progress-card").classList.add("hidden");
      showToast(err.message, "error");
    }
  });

  // ---------------------------------------------------------------------------
  // Tab: Queue & history
  // ---------------------------------------------------------------------------

  const KIND_KEYS = ["encode", "train", "predict", "search", "cluster", "egmof_generate", "egmof_cif", "scaffold"];
  function kindLabel(k) {
    return KIND_KEYS.includes(k) ? t(`history.kind_${k}`) : tx(k);
  }
  function statusBadge(status) {
    if (status === "done") return ["badge-ok", t("common.success")];
    if (status === "error") return ["badge-err", t("common.failed")];
    if (status === "cancelled") return ["badge-warn", t("common.cancelled")];
    return ["badge-muted", status];
  }
  state.historyKind = "";

  function fmtDuration(sec) {
    if (sec === null || sec === undefined) return "-";
    if (sec < 60) return `${sec.toFixed(1)} s`;
    const m = Math.floor(sec / 60);
    const s = Math.round(sec % 60);
    return m < 60 ? `${m}m ${s}s` : `${Math.floor(m / 60)}h ${m % 60}m`;
  }

  function attachJobByKind(kind, jobId, initialJob = null) {
    const slot = normalizeJobSlot(kind);
    if (slot === "encode") return attachEncodeJob(jobId, initialJob);
    if (slot === "train") return attachTrainJob(jobId, initialJob);
    if (slot === "predict") return attachPredictJob(jobId, initialJob);
    if (slot === "search") return attachSearchJob(jobId, initialJob);
    if (slot === "cluster") return attachClusterJob(jobId, initialJob);
    if (slot === "egmof_generate") return attachEgmofGenJob(jobId, initialJob);
    if (slot === "egmof_cif") return attachEgmofCifJob(jobId, initialJob);
  }

  async function inspectQueueJobLog(jobId, kind) {
    const tabBtnId = jobKindToTabBtnId(kind);
    activateTab(tabBtnId);
    const slot = normalizeJobSlot(kind);
    if (!activePollers[slot] || activePollers[slot].jobId !== jobId) {
      try {
        const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
        attachJobByKind(job.kind || kind, jobId, job);
      } catch {
        // ignore
      }
    }
  }

  async function loadQueueRunningLog(jobId) {
    try {
      const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
      state.queueLogCache = state.queueLogCache || {};
      state.queueLogCache[jobId] = Array.isArray(job.logs) ? job.logs : [];
      const box = $("queue-running-log-box");
      if (box && state.queueLogOpenJobId === jobId) {
        const lines = state.queueLogCache[jobId];
        box.textContent = lines.length ? lines.join("\n") : t("common.log_empty");
        box.scrollTop = box.scrollHeight;
      }
    } catch {
      // ignore transient error
    }
  }

  function renderQueue(snap) {
    state.lastQueue = snap;
    const busy = Boolean(snap.running);
    const waiting = snap.queued.length;
    const pill = $("btn-queue-pill");
    pill.classList.toggle("busy", busy);
    $("queue-pill-text").textContent = busy ? tx(snap.running.label) : t("queue.idle");
    $("queue-pill-count").textContent = waiting ? `+${waiting}` : busy ? "1" : "0";
    $("queue-progress").classList.toggle("active", busy);
    const badge = $("nav-queue-badge");
    badge.textContent = String(snap.total);
    badge.classList.toggle("hidden", snap.total === 0);

    $("queue-meta").textContent = busy ? t("history.queue_busy", { waiting }) : t("history.idle");
    const now = $("queue-now");
    now.classList.toggle("busy", busy);
    if (busy) {
      const r = snap.running;
      const prog = r.progress || {};
      const pct = Math.max(0, Math.min(100, Number(prog.percent) || 0));
      const indeterminate = !prog.total && pct <= 0;
      const isCancelling = r.job_status === "cancelling";
      const logOpen = state.queueLogOpenJobId === r.job_id;
      const cachedLogs = (state.queueLogCache && state.queueLogCache[r.job_id]) || [];
      const caption = formatProgressCaption(prog, r.job_status || "running");
      const statusEyebrow = isCancelling
        ? `${t("common.cancelling")} · ${kindLabel(r.kind)}`
        : `${t("history.now_running")} · ${kindLabel(r.kind)}`;

      now.innerHTML = `
        <div class="qn-top">
          <div class="qn-status-label">
            <span class="qn-dot"></span>
            <span class="eyebrow">${escapeHtml(statusEyebrow)}</span>
          </div>
          <span class="qn-time">${fmtDuration(r.running_sec)}</span>
        </div>
        <div class="qn-title-row">
          <span class="qn-title">${escapeHtml(tx(r.label))}</span>
          <span class="qn-job-id">${escapeHtml(t("history.job_id", { id: r.job_id }))}</span>
        </div>
        <div class="job-progress-wrap" style="margin-bottom: 0;">
          <div class="job-progress-track">
            <div class="job-progress-fill${indeterminate ? " indeterminate" : ""}" style="width: ${pct}%"></div>
          </div>
          <div class="job-progress-caption">${escapeHtml(caption || t("common.running"))}</div>
        </div>
        <div class="qn-actions">
          <button type="button" class="qn-log-toggle" id="btn-queue-toggle-log" data-job-id="${escapeHtml(r.job_id)}">
            <span>${logOpen ? "▴" : "▾"}</span>
            <span>${escapeHtml(logOpen ? t("common.hide_log") : t("common.inspect_log"))}</span>
          </button>
          ${
            r.cancellable !== false
              ? `<button type="button" class="btn btn-danger-outline btn-sm" id="btn-queue-cancel-running" data-job-id="${escapeHtml(r.job_id)}" ${isCancelling ? "disabled" : ""}>${escapeHtml(isCancelling ? t("common.cancelling") : t("common.cancel_job"))}</button>`
              : ""
          }
        </div>
        <pre id="queue-running-log-box" class="qn-log-box${logOpen ? "" : " hidden"}">${escapeHtml(
          cachedLogs.length ? cachedLogs.join("\n") : t("common.log_empty")
        )}</pre>
      `;

      const toggleBtn = $("btn-queue-toggle-log");
      if (toggleBtn) {
        toggleBtn.addEventListener("click", () => {
          state.queueLogOpenJobId = state.queueLogOpenJobId === r.job_id ? null : r.job_id;
          renderQueue(state.lastQueue);
          if (state.queueLogOpenJobId === r.job_id) {
            loadQueueRunningLog(r.job_id);
          }
        });
      }
      const cancelRunBtn = $("btn-queue-cancel-running");
      if (cancelRunBtn) {
        cancelRunBtn.addEventListener("click", () => cancelJob(r.job_id, cancelRunBtn));
      }
      if (logOpen) {
        loadQueueRunningLog(r.job_id);
      }
    } else {
      state.queueLogOpenJobId = null;
      now.innerHTML = `<span class="eyebrow">${escapeHtml(t("history.now_running"))}</span><span class="qn-title">${escapeHtml(t("history.idle"))}</span><span class="muted-text">${escapeHtml(t("history.now_idle_hint"))}</span>`;
    }

    const listEl = $("queue-list");
    listEl.innerHTML = waiting
      ? snap.queued
          .map(
            (q) => `
            <div class="queue-item">
              <div class="qi-main">
                <span class="qi-pos">#${q.position}</span>
                <div class="qi-info">
                  <span class="qi-title">${escapeHtml(tx(q.label))} <span class="muted-text">· ${escapeHtml(kindLabel(q.kind))}</span></span>
                  <span class="qi-meta">${escapeHtml(t("history.waited", { dur: fmtDuration(q.waiting_sec) }))}</span>
                </div>
              </div>
              <div class="qi-actions">
                <button type="button" class="btn btn-secondary btn-sm" data-queue-inspect="${escapeHtml(q.job_id)}" data-queue-kind="${escapeHtml(q.kind)}">${escapeHtml(t("common.log_short"))}</button>
                ${
                  q.cancellable !== false
                    ? `<button type="button" class="btn btn-danger-outline btn-sm" data-queue-cancel="${escapeHtml(q.job_id)}">${escapeHtml(t("common.cancel"))}</button>`
                    : ""
                }
              </div>
            </div>`
          )
          .join("")
      : `<div class="empty-state">${escapeHtml(t("history.queue_empty"))}</div>`;

    listEl.querySelectorAll("[data-queue-cancel]").forEach((btn) =>
      btn.addEventListener("click", () => cancelJob(btn.dataset.queueCancel, btn))
    );
    listEl.querySelectorAll("[data-queue-inspect]").forEach((btn) =>
      btn.addEventListener("click", () => inspectQueueJobLog(btn.dataset.queueInspect, btn.dataset.queueKind))
    );
  }

  async function refreshQueue() {
    let snap;
    try {
      snap = await apiJson("/api/queue");
    } catch {
      return;
    }
    renderQueue(snap);

    // A job just left the queue → the history probably has a new row.
    if (state.lastQueueTotal !== undefined && snap.total < state.lastQueueTotal && $("panel-history").classList.contains("active")) {
      loadHistory();
    }
    state.lastQueueTotal = snap.total;
  }

  function historyItem(rec) {
    const [cls, label] = statusBadge(rec.status);
    const summary = Object.entries(rec.summary || {})
      .map(([k, v]) => `<span><b>${escapeHtml(tx(k))}</b>${escapeHtml(tx(v))}</span>`)
      .join("");
    const params = Object.entries(rec.params || {})
      .map(([k, v]) => `<dt>${escapeHtml(tx(k))}</dt><dd>${escapeHtml(typeof v === "object" ? JSON.stringify(v) : tx(v))}</dd>`)
      .join("");
    const files = (rec.outputs || [])
      .map((o) => `<a class="btn btn-secondary btn-sm" href="/api/download/${encodeURIComponent(o.folder)}/${encodeURIComponent(o.name)}" download>${escapeHtml(o.name)}</a>`)
      .join("");
    return `
      <details class="history-item" data-id="${escapeHtml(rec.job_id)}">
        <summary>
          <span class="h-time">${escapeHtml(rec.finished_text || "")}</span>
          <span class="h-kind">${escapeHtml(kindLabel(rec.kind || rec.kind_label))}</span>
          <span><span class="badge ${cls}">${escapeHtml(label)}</span></span>
          <span class="h-summary">${summary || '<span class="muted-text">—</span>'}</span>
          <span class="h-dur">${fmtDuration(rec.duration_sec)}</span>
        </summary>
        <div class="history-body">
          <div>
            <div class="eyebrow" style="margin-top:12px;">${escapeHtml(t("history.params_hdr"))}</div>
            <dl class="kv-list">${params || "<dt>—</dt><dd></dd>"}<dt>${escapeHtml(t("history.engine"))}</dt><dd>${escapeHtml(engineLabel(rec.engine || "-"))}</dd><dt>${escapeHtml(t("history.task_id"))}</dt><dd>${escapeHtml(rec.job_id)}</dd></dl>
          </div>
          <div>
            <div class="eyebrow" style="margin-top:12px;">${escapeHtml(t("history.outputs_hdr"))}</div>
            <div class="file-links">${files || `<span class="muted-text">${escapeHtml(t("history.no_outputs"))}</span>`}</div>
            <div class="control-row" style="margin-top:14px;">
              <button type="button" class="btn btn-danger-outline btn-sm" data-del="${escapeHtml(rec.job_id)}">${escapeHtml(t("history.delete_one"))}</button>
            </div>
          </div>
          ${rec.error ? `<div class="history-err">${escapeHtml(rec.error)}</div>` : ""}
        </div>
      </details>`;
  }

  function renderHistoryData(data) {
    state.lastHistory = data;
    const st = data.stats;
    $("history-stats").innerHTML = `
      <div class="metric-box"><span class="metric-label">${escapeHtml(t("history.stat_total"))}</span><strong>${st.total}</strong></div>
      <div class="metric-box"><span class="metric-label">${escapeHtml(t("history.stat_done"))}</span><strong>${st.by_status.done || 0}</strong></div>
      <div class="metric-box"><span class="metric-label">${escapeHtml(t("history.stat_fail"))}</span><strong>${(st.by_status.error || 0) + (st.by_status.cancelled || 0)}</strong></div>
      <div class="metric-box"><span class="metric-label">${escapeHtml(t("history.stat_runtime"))}</span><strong class="accent">${fmtDuration(st.total_runtime_sec)}</strong></div>`;

    const kinds = [["", t("history.kind_all"), st.total]].concat(
      KIND_KEYS
        .filter((k) => st.by_kind[k])
        .map((k) => [k, kindLabel(k), st.by_kind[k]])
    );
    $("history-kind-chips").innerHTML = kinds
      .map(([k, label, n]) => `<button type="button" class="chip ${state.historyKind === k ? "active" : ""}" data-kind="${k}">${escapeHtml(label)}<small>${n}</small></button>`)
      .join("");
    $("history-kind-chips").querySelectorAll(".chip").forEach((b) =>
      b.addEventListener("click", () => {
        state.historyKind = b.dataset.kind;
        loadHistory();
      })
    );

    $("history-list").innerHTML = data.records.length
      ? data.records.map(historyItem).join("")
      : `<div class="empty-state">${escapeHtml(t("history.empty_list"))}</div>`;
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
    renderHistoryData(data);
  }

  $("history-status").addEventListener("change", loadHistory);
  $("btn-refresh-history").addEventListener("click", () => {
    refreshQueue();
    loadHistory();
  });
  $("btn-clear-history").addEventListener("click", async () => {
    if (!confirm(t("history.confirm_clear"))) return;
    try {
      const r = await apiJson("/api/history/clear", { method: "POST" });
      showToast(t("history.toast_cleared", { n: r.removed }), "success");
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

  function refreshStatusBadgesOnLangChange() {
    if (state.lastEncodeStatus) {
      applyJobBadge($("encode-status-badge"), state.lastEncodeStatus, state.lastEncodeQueuePos || 0);
    }
    if (state.lastTrainStatus) {
      applyJobBadge($("train-status-badge"), state.lastTrainStatus, state.lastTrainQueuePos || 0, {
        runningLabel: t("train.status_training"),
        doneLabel: t("train.status_done"),
      });
    }
    if (state.lastPredictStatus) {
      applyJobBadge($("pred-status-badge"), state.lastPredictStatus, state.lastPredictQueuePos || 0);
    }
    if (state.lastSearchStatus) {
      applyJobBadge($("search-status-badge"), state.lastSearchStatus, state.lastSearchQueuePos || 0, {
        doneLabel: t("common.complete"),
      });
    }
    if (state.lastClusterStatus) {
      applyJobBadge($("cluster-status-badge"), state.lastClusterStatus, state.lastClusterQueuePos || 0, {
        doneLabel: t("common.complete"),
      });
    }
    if (state.lastEgmofGenStatus) {
      applyJobBadge($("egmof-gen-status-badge"), state.lastEgmofGenStatus, state.lastEgmofGenQueuePos || 0);
    }
  }

  function rerenderOnLangChange() {
    if (state.lastSystem && state.lastSystemOk) {
      renderSystemTelemetry(state.lastSystem);
      renderSystemTab(state.lastSystem);
      renderModelsDropdown(state.lastSystem.models || []);
    } else if (state.lastSystemOk === false) {
      $("pill-vram").textContent = t("gpu.disconnected");
    }
    if (state.lastEncodeCsvInfo) {
      $("encode-csv-info").textContent = t("encode.csv_loaded", {
        name: state.lastEncodeCsvInfo.fileName,
        rows: state.lastEncodeCsvInfo.rowCount,
      });
      const autoOpt = $("encode-csv-name-col")?.querySelector('option[value=""]');
      if (autoOpt) autoOpt.textContent = t("encode.auto_number");
    }
    if (state.lastInspect) {
      renderInspectResult(state.lastInspect);
    } else {
      $("inspect-summary").textContent = t("encode.inspect_waiting");
      $("inspect-grid").innerHTML = `<div class="empty-state">${escapeHtml(t("encode.inspect_empty"))}</div>`;
    }
    if (state.lastEncodeResult) {
      renderEncodeResults(state.lastEncodeResult);
    }
    if (state.lastTrainDatasetInfo) {
      const info = state.lastTrainDatasetInfo;
      if (info.mode === "esol") {
        $("train-dataset-status").textContent = t("train.esol_loaded", { n: info.count });
      } else if (info.mode === "csv_loaded") {
        $("train-dataset-status").textContent = t("train.csv_loaded", { name: info.fileName, rows: info.rowCount });
      } else if (info.mode === "ready") {
        $("train-dataset-status").textContent = t("train.data_ready", { n: info.count, sCol: info.sCol, tCol: info.tCol });
      }
    }
    if (state.lastTrainResult) renderTrainResults(state.lastTrainResult);
    if (state.lastPredictResult) renderPredictResults(state.lastPredictResult);
    updateScaffoldParamLabel();
    if (state.lastScaffoldResult) renderScaffoldResults(state.lastScaffoldResult);
    if (state.egmofStatus) renderEgmofStatus(state.egmofStatus);
    if (state.egmofExtracted) {
      renderEgmofExtraction(state.egmofExtracted, state.lastEgmofMetrics, state.egmofMofCsvName);
    } else if (state.egmofMofs.length) {
      renderEgmofMofs(state.egmofMofs, state.lastEgmofMetrics, state.egmofMofCsvName);
    }
    if (state.libraries) renderLibraryDropdowns();
    if (state.lastLibraryMolecules) renderLibraryMolecules(state.lastLibraryMolecules);
    updateSearchMinScoreVal();
    if (state.lastSearchResult) renderSearchResults(state.lastSearchResult);
    if (state.lastClusterResult) renderClusterResults(state.lastClusterResult);
    if (state.lastQueue) renderQueue(state.lastQueue);
    if (state.lastHistory) renderHistoryData(state.lastHistory);
    refreshStatusBadgesOnLangChange();
  }

  window.addEventListener("zao-lang-change", rerenderOnLangChange);

  // Re-paint theme-dependent chart colours when the theme toggle flips.
  new MutationObserver(() => {
    if (state.lastEncodeResult) renderCosineHeatmap(state.lastEncodeResult.cosine);
  }).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

  async function reattachActiveJobs(queueSnap) {
    const candidates = new Map();
    const stored = loadStoredActiveJobs();
    Object.entries(stored).forEach(([slot, jobId]) => {
      if (jobId) candidates.set(normalizeJobSlot(slot), jobId);
    });
    if (queueSnap) {
      const entries = [];
      if (queueSnap.running) entries.push(queueSnap.running);
      if (Array.isArray(queueSnap.queued)) entries.push(...queueSnap.queued);
      entries.forEach((item) => {
        if (item && item.job_id && item.kind) {
          candidates.set(normalizeJobSlot(item.kind), item.job_id);
        }
      });
    }
    for (const [slot, jobId] of candidates.entries()) {
      try {
        const job = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
        attachJobByKind(job.kind || slot, jobId, job);
      } catch (err) {
        if (err && err.status === 404) {
          clearActiveJob(slot);
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Init
  // ---------------------------------------------------------------------------

  async function init() {
    try {
      state.presets = await apiJson("/api/presets");
    } catch {
      // ignore
    }
    updateScaffoldParamLabel();
    updateSearchMinScoreVal();
    await refreshSystem(false);
    await refreshEgmofStatus();
    state.systemTimer = setInterval(() => refreshSystem(false), 5000);
    await refreshQueue();
    await reattachActiveJobs(state.lastQueue);
    state.queueTimer = setInterval(refreshQueue, 2000);
  }

  init();
})();
