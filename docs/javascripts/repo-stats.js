// 从页面快照和同站 JSON 展示仓库统计，不再依赖访客的 GitHub API 配额。
(() => {
  const sources = document.querySelectorAll("[data-mineru-source]");
  if (!sources.length) return;

  const url = new URL("../repo-stats.json", document.currentScript.src);
  const storageKey = `mineru.repo-stats:${url.pathname}`;
  const maxAge = 60 * 60 * 1000;
  let displayed = null;

  // 只接受本仓库的有效统计，零值合法，空对象和错误响应不能替换旧值。
  function valid(stats) {
    return stats && stats.repository === "opendatalab/MinerU"
      && Number.isSafeInteger(stats.stars) && stats.stars >= 0
      && Number.isSafeInteger(stats.forks) && stats.forks >= 0
      && (stats.version === null || typeof stats.version === "string")
      && typeof stats.updated_at === "string" && Number.isFinite(Date.parse(stats.updated_at));
  }

  // 沿用主题的紧凑数字风格，完整数值保留在可访问标签和悬浮提示中。
  function formatCount(value) {
    return new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(value).toLowerCase();
  }

  // 同时更新桌面和移动导航；通过 textContent 写入，且不让较旧快照覆盖新值。
  function render(stats) {
    if (!valid(stats) || (displayed && Date.parse(stats.updated_at) < Date.parse(displayed.updated_at))) return false;
    displayed = stats;
    for (const source of sources) {
      const repository = source.querySelector(".md-source__repository");
      repository.querySelector(".md-source__facts")?.remove();
      const facts = document.createElement("ul");
      facts.className = "md-source__facts";
      for (const field of ["version", "stars", "forks"]) {
        const value = stats[field];
        if (value === null || value === "") continue;
        const item = document.createElement("li");
        item.className = `md-source__fact md-source__fact--${field}`;
        item.textContent = typeof value === "number" ? formatCount(value) : value;
        item.title = `${field}: ${value}`;
        item.setAttribute("aria-label", item.title);
        facts.append(item);
      }
      repository.append(facts);
      repository.classList.add("md-source__repository--active");
    }
    return true;
  }

  // 先展示发布时内嵌的快照，随后尝试浏览器中较新的成功结果。
  try {
    render(JSON.parse(document.getElementById("__repo_stats")?.textContent || "null"));
  } catch {
    // 损坏的可选快照不阻止从同站 JSON 恢复。
  }
  let cached = null;
  try {
    cached = JSON.parse(localStorage.getItem(storageKey));
    render(cached?.stats);
  } catch {
    // 浏览器禁用存储时仍可正常获取和展示统计。
  }
  if (valid(cached?.stats) && Number.isFinite(cached.savedAt)
    && Date.now() - cached.savedAt >= 0 && Date.now() - cached.savedAt < maxAge) return;

  // 每个浏览器最多每小时刷新一次；失败保留有效快照，且不缓存失败结果。
  async function refresh() {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5000);
    try {
      const response = await fetch(url, { signal: controller.signal, cache: "no-cache", credentials: "omit" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const stats = await response.json();
      if (!valid(stats)) throw new Error("Invalid repository statistics");
      if (render(stats)) {
        try {
          localStorage.setItem(storageKey, JSON.stringify({ stats, savedAt: Date.now() }));
        } catch {
          // 存储失败只影响下次访问的缓存，不影响本次显示。
        }
      }
    } catch (error) {
      console.warn("Repository statistics unavailable; keeping the last valid snapshot.", error);
    } finally {
      clearTimeout(timeout);
    }
  }
  refresh();
})();
