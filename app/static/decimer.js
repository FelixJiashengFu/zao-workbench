// One dialog for all SMILES panels. Upload only on an explicit click. Edits
// and previews always use Workbench's local RDKit service.
window.ZAO_DECIMER = {
  init({ apiJson, createLatestRunner, t, tx, append }) {
    const $ = (part) => document.getElementById("decimer-" + part);
    const dialog = $("dialog");
    const file = $("file");
    const consent = $("consent");
    const start = $("start");
    const runner = createLatestRunner("decimer");
    const panelKeys = { encode: "history.kind_encode", pred: "history.kind_predict", scaffold: "history.kind_scaffold" };
    let target, config, timer;
    let rows = [];

    function status(message, error = false) {
      $("status").textContent = message;
      $("status").classList.toggle("error", error);
    }

    function reset() {
      runner.abort();
      clearTimeout(timer);
      rows = [];
      file.value = "";
      file.disabled = !config?.available;
      consent.checked = false;
      consent.disabled = true;
      start.disabled = true;
      start.classList.remove("hidden");
      $("cancel").classList.add("hidden");
      $("apply").disabled = true;
      $("results").replaceChildren();
      $("warnings").textContent = "";
      $("retry").classList.add("hidden");
      $("review").classList.add("hidden");
      $("footer").classList.add("hidden");
      $("upload").classList.toggle("hidden", !config?.available);
      $("setup").classList.add("hidden");
      dialog.classList.remove("reviewing");
      status("");
    }

    async function open(panel) {
      target = panel;
      config = null;
      reset();
      status(t("common.loading"));
      dialog.showModal();
      try {
        const outcome = await runner.run(({ signal }) => apiJson("/api/decimer/status", { signal }));
        if (outcome.stale) return;
        config = outcome.result;
        status("");
        if (config.reason === "configuration" || config.reason === "unavailable") {
          status(t("decimer." + config.reason), true);
          return;
        }
        if (!config.available || !config.endpoint) {
          $("command").textContent = config.build_command;
          $("setup").classList.remove("hidden");
          return;
        }
        $("endpoint").textContent = config.endpoint;
        $("limits").textContent = t("decimer.limits", { mb: Number((config.max_bytes / 1048576).toPrecision(4)) });
        file.disabled = false;
        $("upload").classList.remove("hidden");
        file.focus();
      } catch (err) {
        status(tx(err.message), true);
      }
    }

    Object.keys(panelKeys).forEach((panel) => {
      document.getElementById("btn-decimer-" + panel).addEventListener("click", () => open(panel));
    });
    $("close").addEventListener("click", () => dialog.close());
    dialog.addEventListener("close", () => {
      if (dialog.open) return;
      config = null;
      reset();
    });
    $("reset").addEventListener("click", () => {
      reset();
      file.focus();
    });

    file.addEventListener("change", () => {
      if (!config?.available || file.disabled) {
        file.value = "";
        return;
      }
      const picked = file.files[0];
      const invalid = picked && (!picked.size || picked.size > config.max_bytes ||
        !/\.(pdf|png|jpe?g|webp|heic)$/i.test(picked.name));
      status(invalid ? t("decimer.bad_file") : "", invalid);
      consent.checked = false;
      consent.disabled = !picked || invalid;
      start.disabled = true;
    });
    consent.addEventListener("change", () => { start.disabled = !consent.checked; });

    async function recognize({ signal, isCurrent }) {
      const response = await fetch("/api/decimer/recognize", {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream", "X-ZAO-DECIMER-Consent": config.endpoint },
        body: file.files[0],
        signal,
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || `HTTP ${response.status}`);
      }

      // A chunk can contain partial UTF-8, half a line, or multiple events.
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      const fragments = [];
      const stages = ["upload", "queued", "render", "segment", "recognise", "check", "crops", "running"];
      while (isCurrent()) {
        const { value, done } = await reader.read();
        if (!isCurrent()) return;
        // Scan each chunk once, even when the final line contains many PNGs.
        const lines = decoder.decode(value, { stream: !done }).split("\n");
        const tail = done ? "" : lines.pop();
        for (const part of lines) {
          fragments.push(part);
          const line = fragments.join("");
          fragments.length = 0;
          if (!line.trim()) continue;
          const event = JSON.parse(line);
          if (event.type === "error") throw new Error(event.message);
          if (event.type === "done") return event;
          const stage = stages.includes(event.stage) ? event.stage : "running";
          const count = event.count > 0 ? " · " + t("decimer.count", { n: event.count }) : "";
          status(t("decimer." + stage) + count);
        }
        if (done) throw new Error(t("decimer.interrupted"));
        if (tail) fragments.push(tail);
      }
    }

    function endUpload() {
      file.disabled = false;
      consent.disabled = false;
      consent.checked = false;
      start.classList.remove("hidden");
      $("cancel").classList.add("hidden");
    }

    $("cancel").addEventListener("click", () => {
      runner.abort();
      endUpload();
      status(t("common.cancelled"));
      consent.focus();
    });
    start.addEventListener("click", async () => {
      if (!consent.checked || consent.disabled || !file.files[0]) return;
      start.disabled = true;
      start.classList.add("hidden");
      file.disabled = consent.disabled = true;
      $("cancel").classList.remove("hidden");
      $("cancel").focus();
      status(t("decimer.upload"));
      try {
        const outcome = await runner.run(recognize);
        if (!outcome.stale) review(outcome.result);
      } catch (err) {
        endUpload();
        status(tx(err.message), true);
        consent.focus();
      }
    });

    function selected() {
      return rows.filter((row) => row.box.checked && !row.box.disabled && row.checkedValue === row.input.value);
    }

    function updateApply() {
      const n = selected().length;
      $("apply").disabled = !n;
      $("apply").textContent = t("decimer.apply", { n, panel: t(panelKeys[target]) });
    }

    function picture(container, src, label, className) {
      container.disabled = !src;
      container.textContent = t("decimer.no_image");
      if (!src) return;
      const image = new Image();
      image.className = className;
      image.alt = label;
      image.onerror = () => {
        if (image.parentNode) {
          container.textContent = t("decimer.no_image");
          container.disabled = true;
        }
      };
      image.src = src;
      container.replaceChildren(image);
    }

    function makeRow(result) {
      const el = $("row-template").content.firstElementChild.cloneNode(true);
      const box = el.querySelector('[type="checkbox"]');
      const input = el.querySelector('[type="text"]');
      const check = el.querySelector(".decimer-check");
      const [source, preview] = el.querySelectorAll(".decimer-image");
      for (const image of [source, preview]) {
        image.title = t("decimer.zoom");
        image.addEventListener("click", () => {
          const enlarged = el.classList.toggle("enlarged");
          source.setAttribute("aria-pressed", String(enlarged));
          preview.setAttribute("aria-pressed", String(enlarged));
        });
      }
      const name = `DECIMER_p${result.page}_${result.index + 1}`;
      const label = t("decimer.molecule", { page: result.page, n: result.index + 1 });
      el.querySelector("strong").textContent = label;
      el.querySelector("figcaption").textContent = t("decimer.original");
      const crop = result.crop?.startsWith("data:image/png;base64,") ? result.crop : null;
      picture(source, crop, label + " · " + t("decimer.original"), "crop");
      if (Number.isFinite(result.confidence)) {
        el.querySelector(".decimer-confidence").textContent = t("decimer.confidence", {
          value: (result.confidence * 100).toFixed(1),
        });
      }
      const flags = [];
      if (Number.isFinite(result.confidence) && result.confidence < 0.8) flags.push(t("decimer.low"));
      if (result.is_structure === false) flags.push(t("decimer.not_structure"));
      if (!result.valid) flags.push(t("decimer.unverified"));
      el.querySelector(".decimer-flags").textContent = flags.join(" · ");
      input.setAttribute("aria-label", label + " · SMILES");
      input.value = result.smiles.replace(/[\r\n]/g, " ");
      const row = { name, box, input, check, preview, result };
      input.addEventListener("input", () => {
        box.checked = false;
        box.disabled = true;
        row.checkedValue = null;
        check.textContent = t("decimer.local");
        preview.disabled = true;
        preview.replaceChildren();
        updateApply();
        runner.abort();
        clearTimeout(timer);
        timer = setTimeout(validate, 300);
      });
      box.addEventListener("change", updateApply);
      $("results").append(el);
      return row;
    }

    async function validate() {
      $("retry").classList.add("hidden");
      const pending = rows.filter((row) => {
        const value = row.input.value;
        if (row.checkedValue === value) return false;
        if (!value || value.length > 2048 || /[\s,\x00-\x1f\x7f]/.test(value)) {
          row.check.textContent = t("decimer.invalid");
          row.check.className = "decimer-check error";
          return false;
        }
        row.check.textContent = t("decimer.local");
        row.check.className = "decimer-check";
        return true;
      });
      if (!pending.length) return;
      const smiles = pending.map((row) => row.input.value);
      try {
        const outcome = await runner.run(({ signal }) => apiJson("/api/inspect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ smiles }),
          signal,
        }));
        if (outcome.stale) return;
        const items = outcome.result.items;
        if (items.length !== pending.length) throw new Error(t("decimer.interrupted"));
        pending.forEach((row, i) => {
          const item = items[i];
          const valid = Boolean(item.canonical_smiles);
          const incomplete = row.result.incomplete && smiles[i] === row.result.smiles;
          row.checkedValue = smiles[i];
          row.box.disabled = !valid || incomplete;
          if (row.box.disabled) {
            row.check.className = "decimer-check error";
            row.check.textContent = incomplete ? t("decimer.incomplete") : t("encode.invalid_smiles");
          } else {
            row.check.className = "decimer-check " + (item.eligible ? "eligible" : "warning");
            row.check.textContent = item.eligible ? t("decimer.eligible") : t("decimer.ineligible", { reason: tx(item.reason) });
          }
          // Display only the local drawing, in a non-interactive image context.
          const svg = item.svg ? "data:image/svg+xml;charset=utf-8," + encodeURIComponent(item.svg) : null;
          picture(row.preview, svg, row.name + " · RDKit", "drawing");
        });
      } catch (err) {
        for (const row of pending) row.check.textContent = t("decimer.check_failed", { msg: tx(err.message) });
        $("retry").classList.remove("hidden");
      }
    }

    function review(job) {
      const count = job.results.length;
      status(count ? t("decimer.summary", { count, pages: job.pages, processed: job.pages_processed }) : t("decimer.none"));
      const warnings = job.warnings.slice();
      if (job.truncated) warnings.unshift(t("decimer.truncated", { n: job.structures_dropped }));
      $("warnings").textContent = warnings.join("\n");
      $("hint").classList.toggle("hidden", !count);
      rows = job.results.map(makeRow);
      $("upload").classList.add("hidden");
      $("review").classList.remove("hidden");
      $("footer").classList.remove("hidden");
      dialog.classList.add("reviewing");
      updateApply();
      $("close").focus();
      validate();
    }

    $("retry").addEventListener("click", validate);
    $("apply").addEventListener("click", () => {
      const molecules = selected().map((row) => ({ name: row.name, smiles: row.checkedValue }));
      if (!molecules.length) return;
      dialog.close();
      append(target, molecules);
    });
  },
};
