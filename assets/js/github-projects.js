/*
  Adds every public GitHub repo to the Projects grid automatically.
  - Curated cards (PROJECTS in index.html) keep their richer text and come first.
  - New repos appear as cards in the same format: language label, title,
    description, tags and a GitHub link.
  - Description = repo "About" text; if empty, the first paragraph of README.md.
  - Hide a repo: add the GitHub topic "no-portfolio". Forks and archived repos are skipped.
*/
(function () {
  const USER = "ruslancabbarov";
  const CACHE_KEY = "gh_projects_v2";
  const TTL = 30 * 60 * 1000;

  const PALETTE = [
    ["#34d399", "#047857"], ["#22d3ee", "#0e7490"], ["#a78bfa", "#6d28d9"],
    ["#fbbf24", "#b45309"], ["#38bdf8", "#0369a1"], ["#f472b6", "#be185d"]
  ];
  const ICONS = {
    "Jupyter Notebook": "fa-chart-line", Python: "fa-code", R: "fa-chart-line",
    JavaScript: "fa-globe", TypeScript: "fa-globe", HTML: "fa-globe", CSS: "fa-globe",
    SQL: "fa-database"
  };

  const esc = s => String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const pretty = name => name.replace(/[-_]+/g, " ").trim();

  function cacheGet() {
    try {
      const raw = localStorage.getItem(CACHE_KEY);
      if (!raw) return null;
      const { t, data } = JSON.parse(raw);
      return Date.now() - t < TTL ? data : null;
    } catch (e) { return null; }
  }
  function cacheSet(data) {
    try { localStorage.setItem(CACHE_KEY, JSON.stringify({ t: Date.now(), data })); } catch (e) {}
  }

  async function fetchRepos() {
    const cached = cacheGet();
    if (cached) return cached;
    const res = await fetch(`https://api.github.com/users/${USER}/repos?per_page=100&sort=pushed&type=owner`);
    if (!res.ok) throw new Error("GitHub API " + res.status);
    const repos = (await res.json()).map(r => ({
      name: r.name, description: r.description, language: r.language,
      topics: r.topics || [], html_url: r.html_url, fork: r.fork, archived: r.archived
    }));
    cacheSet(repos);
    return repos;
  }

  async function readmeSummary(name) {
    try {
      const res = await fetch(`https://raw.githubusercontent.com/${USER}/${name}/HEAD/README.md`);
      if (!res.ok) return "";
      const para = [];
      for (const line of (await res.text()).split("\n")) {
        const s = line.trim();
        if (!s) { if (para.length) break; continue; }
        if (/^(#|!|\[|<|\||```|---|===)/.test(s)) { if (para.length) break; continue; }
        para.push(s.replace(/[*_`]/g, ""));
      }
      const text = para.join(" ");
      return text.length >= 40 ? text.slice(0, 220) + (text.length > 220 ? "…" : "") : "";
    } catch (e) { return ""; }
  }

  async function autoCard(repo, i) {
    let desc = (repo.description || "").trim();
    if (!desc) desc = await readmeSummary(repo.name);
    if (!desc) desc = "No description yet. Add one in the repository’s About section and it will appear here automatically.";
    const [c, l] = PALETTE[(PROJECTS.length + i) % PALETTE.length];
    const tags = [...new Set([repo.language, ...repo.topics].filter(Boolean))].slice(0, 5);
    return {
      k: esc(repo.language || "Project"),
      i: ICONS[repo.language] || "fa-folder-open",
      c, l,
      t: esc(pretty(repo.name)),
      d: esc(desc),
      tags: tags.map(esc),
      url: repo.html_url,
      g: repo.name
    };
  }

  async function load() {
    try {
      const repos = (await fetchRepos()).filter(r =>
        !r.fork && !r.archived &&
        r.name.toLowerCase() !== USER &&
        !r.name.toLowerCase().endsWith(".github.io") &&
        !r.topics.includes("no-portfolio"));

      const known = new Set(PROJECTS.map(p => p.g.toLowerCase()));
      const fresh = repos.filter(r => !known.has(r.name.toLowerCase()));
      const cards = await Promise.all(fresh.map(autoCard));
      renderProjects([...PROJECTS, ...cards]);
    } catch (e) {
      console.warn("GitHub projects not loaded:", e);   // curated cards stay visible
    }
  }

  load();
})();