/*
 * 主题切换（亮 / 暗）：在 <head> 中同步执行，先于首帧写入 data-theme，避免闪白。
 * 偏好保存在 localStorage（键 zao-theme）；未保存时跟随系统 prefers-color-scheme。
 */
(() => {
  "use strict";
  const KEY = "zao-theme";
  const root = document.documentElement;

  function stored() {
    try {
      const v = localStorage.getItem(KEY);
      return v === "dark" || v === "light" ? v : null;
    } catch (_) {
      return null;
    }
  }

  function systemPrefersDark() {
    return typeof matchMedia === "function" && matchMedia("(prefers-color-scheme: dark)").matches;
  }

  const tr = (key, fallback) =>
    window.ZAO_I18N && typeof window.ZAO_I18N.t === "function" ? window.ZAO_I18N.t(key) : fallback;

  function apply(theme) {
    root.setAttribute("data-theme", theme);
    const btn = document.getElementById("btn-theme-toggle");
    if (btn) {
      btn.setAttribute("aria-pressed", theme === "dark" ? "true" : "false");
      btn.setAttribute("aria-label", tr("theme.aria", "切换亮 / 暗主题"));
      btn.title =
        theme === "dark"
          ? tr("theme.to_light", "切换到亮色主题")
          : tr("theme.to_dark", "切换到暗色主题");
    }
  }

  // ?theme=dark|light 仅对本次访问生效、不写入 localStorage（便于截图与文档）。
  const forced = new URLSearchParams(location.search).get("theme");
  apply(forced === "dark" || forced === "light" ? forced : stored() || (systemPrefersDark() ? "dark" : "light"));

  document.addEventListener("DOMContentLoaded", () => {
    const btn = document.getElementById("btn-theme-toggle");
    if (!btn) return;
    apply(root.getAttribute("data-theme") || "light");
    btn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      apply(next);
      try {
        localStorage.setItem(KEY, next);
      } catch (_) {
        /* 隐私模式下忽略 */
      }
    });
  });

  window.addEventListener("zao-lang-change", () => {
    apply(root.getAttribute("data-theme") || "light");
  });
})();
