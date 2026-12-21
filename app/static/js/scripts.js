// CineHPC front-end: talks to the Flask REST API.
(function () {
  "use strict";

  const state = { method: "hybrid", similarMethod: "collaborative", similarItem: null, nUsers: 610 };
  const $ = (id) => document.getElementById(id);

  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  }

  async function api(path) {
    const res = await fetch(path);
    let body;
    try { body = await res.json(); } catch (e) { body = { error: `HTTP ${res.status}` }; }
    if (!res.ok) throw new Error(body.error || `HTTP ${res.status}`);
    return body;
  }

  function fmt(x, digits = 3) {
    return typeof x === "number" ? x.toFixed(digits) : "–";
  }

  function card(m, opts = {}) {
    const hue = (m.item_id * 47) % 360;
    const genres = (m.genres || []);
    let line = "";
    if (m.user_rating !== undefined) line = `<div class="movie-user-rating">Rated ${esc(m.user_rating)} ★</div>`;
    else if (m.predicted_rating !== undefined) line = `<div class="movie-score">Predicted ${esc(m.predicted_rating)} ★</div>`;
    else if (m.similarity !== undefined) line = `<div class="movie-score">Similarity ${fmt(m.similarity, 2)}</div>`;
    const avg = m.avg_rating ? `Avg ${esc(m.avg_rating)} ★ · ${esc(m.n_ratings)} ratings` : "No ratings yet";
    return `
      <article class="movie-card">
        <div class="title-card" style="background: linear-gradient(135deg, hsl(${hue},55%,34%), hsl(${(hue + 40) % 360},60%,16%));">
          ${opts.rank ? `<span class="tc-rank">${opts.rank}</span>` : ""}
          ${m.year ? `<span class="tc-year">${esc(m.year)}</span>` : ""}
          <div class="tc-title">${esc(m.title)}</div>
          <div class="tc-genre">${esc(genres.slice(0, 2).join(" · "))}</div>
        </div>
        <div class="movie-info">
          <div class="movie-meta">${esc(genres.join(", ") || "No genre listed")}</div>
          ${line}
          <div class="movie-meta">${avg}</div>
          <div class="movie-actions">
            <button type="button" data-similar="${m.item_id}" data-title="${esc(m.title)}">Similar</button>
            ${m.tmdb_url ? `<a href="${esc(m.tmdb_url)}" target="_blank" rel="noopener">TMDB</a>` : ""}
            ${m.imdb_url ? `<a href="${esc(m.imdb_url)}" target="_blank" rel="noopener">IMDb</a>` : ""}
          </div>
        </div>
      </article>`;
  }

  function grid(movies, opts = {}) {
    if (!movies.length) return `<div class="empty">Nothing to show.</div>`;
    const cls = opts.row ? "movies-row" : "movies-grid";
    return `<div class="${cls}">${movies.map((m, i) => card(m, { rank: opts.ranked ? i + 1 : null })).join("")}</div>`;
  }

  // ------------------------------------------------------------ recommendations
  async function loadRecommendations() {
    const userId = parseInt($("userId").value, 10);
    if (!Number.isInteger(userId)) { $("recommendationsContainer").innerHTML = `<div class="error">Enter a numeric user ID.</div>`; return; }
    history.replaceState(null, "", `?user=${userId}&method=${state.method}`);
    $("recTitle").textContent = `Recommended for user ${userId}`;
    $("recNotice").innerHTML = "";
    $("recommendationsContainer").innerHTML = `<div class="loading">Scoring 9,742 movies…</div>`;
    $("historyContainer").innerHTML = `<div class="loading">Loading history…</div>`;
    try {
      const data = await api(`/api/recommend?user_id=${userId}&top_n=12&method=${state.method}`);
      if (data.cold_start) {
        $("recNotice").innerHTML = `<div class="notice">User ${userId} is not in the dataset, so these are the most popular movies (cold start). Valid IDs are 1–${state.nUsers}.</div>`;
      }
      $("recSub").textContent = data.cold_start
        ? "Cold-start fallback: popularity."
        : `Method: ${data.method}. User has rated ${data.n_rated} movies; those are excluded.`;
      $("recommendationsContainer").innerHTML = grid(data.recommendations, { ranked: true });
    } catch (e) {
      $("recommendationsContainer").innerHTML = `<div class="error">${esc(e.message)}</div>`;
    }
    try {
      const h = await api(`/api/users/${userId}/history?limit=15`);
      $("historyTitle").textContent = `User ${userId} rated ${h.n_rated} movies (average ${h.avg_rating} ★) — highest rated`;
      $("favGenres").innerHTML = h.favourite_genres.map((g) => `<span class="chip">${esc(g)}</span>`).join("");
      $("historyContainer").innerHTML = grid(h.history, { row: true });
    } catch (e) {
      $("historyTitle").textContent = "Rating history";
      $("favGenres").innerHTML = "";
      $("historyContainer").innerHTML = `<div class="empty">${esc(e.message)}</div>`;
    }
  }

  // ------------------------------------------------------------------- explore
  async function search() {
    const q = $("searchInput").value.trim();
    if (!q) return;
    $("searchResults").innerHTML = `<div class="loading">Searching…</div>`;
    try {
      const data = await api(`/api/movies/search?q=${encodeURIComponent(q)}&limit=12`);
      $("searchResults").innerHTML = data.count ? grid(data.results) : `<div class="empty">No movie matches “${esc(q)}”.</div>`;
    } catch (e) {
      $("searchResults").innerHTML = `<div class="error">${esc(e.message)}</div>`;
    }
  }

  async function loadSimilar() {
    if (!state.similarItem) return;
    $("similarSection").classList.remove("hidden");
    $("similarTitle").textContent = `Similar to “${state.similarItem.title}”`;
    $("similarResults").innerHTML = `<div class="loading">Computing similarities…</div>`;
    try {
      const data = await api(`/api/similar_items?item_id=${state.similarItem.id}&top_n=12&method=${state.similarMethod}`);
      $("similarResults").innerHTML = data.count ? grid(data.similar_items)
        : `<div class="empty">Not enough ratings for this movie to find neighbours with the ALS model. Try “Same genres &amp; tags”.</div>`;
    } catch (e) {
      $("similarResults").innerHTML = `<div class="error">${esc(e.message)}</div>`;
    }
    $("similarSection").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // ---------------------------------------------------------------- statistics
  async function loadStats() {
    try {
      const s = await api("/api/stats");
      state.nUsers = s.n_users;
      $("userId").max = String(s.n_users);
      const run = s.training_run || {};
      const tiles = [
        [s.n_users.toLocaleString(), "users"],
        [s.n_items.toLocaleString(), "movies"],
        [s.n_ratings.toLocaleString(), "ratings"],
        [`${run.mpi_ranks ?? "–"} × ${run.threads_per_rank ?? "–"}`, "MPI ranks × threads"],
        [run.training_time_s !== undefined ? `${run.training_time_s.toFixed(2)} s` : "–", "training time (both ALS models)"],
        [s.embedding_dim, "latent factors"],
      ];
      let html = `<div class="stats-grid">${tiles.map(([v, l]) => `<div class="stat"><div class="v">${esc(v)}</div><div class="l">${esc(l)}</div></div>`).join("")}</div>`;
      const tm = s.test_metrics;
      if (tm) {
        const rp = tm.rating_prediction;
        const rows = [["Global mean baseline", rp.global_mean_baseline], ["Bias baseline (μ + bᵤ + bᵢ)", rp.bias_baseline], ["ALS matrix factorisation", rp.als]];
        const bestRmse = Math.min(...rows.map((r) => r[1].rmse));
        html += `<h3 class="section-sub" style="margin-left:0;color:#ddd">Rating prediction (test split)</h3>
          <table class="metrics"><tr><th>Model</th><th>RMSE</th><th>MAE</th></tr>
          ${rows.map(([n, r]) => `<tr class="${r.rmse === bestRmse ? "best" : ""}"><td>${esc(n)}</td><td>${fmt(r.rmse, 4)}</td><td>${fmt(r.mae, 4)}</td></tr>`).join("")}
          </table>`;
        const order = ["popular", "content", "collaborative", "hybrid"];
        const bestNdcg = Math.max(...order.map((m) => tm.ranking[m]["ndcg@10"]));
        html += `<h3 class="section-sub" style="margin-left:0;color:#ddd">Top-10 recommendation (test split, relevant = rated ≥ 4★)</h3>
          <table class="metrics"><tr><th>Method</th><th>Precision@10</th><th>Recall@10</th><th>NDCG@10</th><th>Hit rate@10</th><th>Coverage</th></tr>
          ${order.map((m) => { const r = tm.ranking[m]; return `<tr class="${r["ndcg@10"] === bestNdcg ? "best" : ""}"><td>${esc(m)}</td><td>${fmt(r["precision@10"])}</td><td>${fmt(r["recall@10"])}</td><td>${fmt(r["ndcg@10"])}</td><td>${fmt(r["hit_rate@10"])}</td><td>${fmt(r["coverage@10"])}</td></tr>`; }).join("")}
          </table>`;
        const w = s.hybrid_weights || {};
        html += `<p class="note">Hybrid weights (chosen on the validation split): collaborative ${w.collaborative}, content ${w.content}, popularity ${w.popularity}. Trained ${esc(s.trained_at || "")}.</p>`;
      } else {
        html += `<p class="note">No evaluation results found (models/metrics.json).</p>`;
      }
      $("statsContainer").innerHTML = html;
    } catch (e) {
      $("statsContainer").innerHTML = `<div class="error">${esc(e.message)}</div>`;
    }
  }

  // ------------------------------------------------------------------- wiring
  function setActive(groupId, method) {
    document.querySelectorAll(`#${groupId} button`).forEach((b) => b.classList.toggle("active", b.dataset.method === method));
  }

  document.addEventListener("DOMContentLoaded", () => {
    const params = new URLSearchParams(location.search);
    if (params.get("user")) $("userId").value = params.get("user");
    if (["hybrid", "collaborative", "content", "popular"].includes(params.get("method"))) {
      state.method = params.get("method");
      setActive("methodPicker", state.method);
    }

    $("getRecs").addEventListener("click", loadRecommendations);
    $("userId").addEventListener("keydown", (e) => { if (e.key === "Enter") loadRecommendations(); });
    $("randomUser").addEventListener("click", () => {
      $("userId").value = 1 + Math.floor(Math.random() * state.nUsers);
      loadRecommendations();
    });
    $("methodPicker").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-method]");
      if (!b) return;
      state.method = b.dataset.method;
      setActive("methodPicker", state.method);
      loadRecommendations();
    });
    $("similarPicker").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-method]");
      if (!b) return;
      state.similarMethod = b.dataset.method;
      setActive("similarPicker", state.similarMethod);
      loadSimilar();
    });
    $("searchBtn").addEventListener("click", search);
    $("searchInput").addEventListener("keydown", (e) => { if (e.key === "Enter") search(); });
    document.body.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-similar]");
      if (!b) return;
      state.similarItem = { id: b.dataset.similar, title: b.dataset.title };
      loadSimilar();
    });

    loadStats();
    loadRecommendations();
  });
})();
