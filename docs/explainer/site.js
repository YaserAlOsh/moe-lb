/* Explainer site: navigation, data helpers and small SVG charts (no external libraries). */
(function () {
  "use strict";

  const PAGES = [
    ["index.html", "The project on one page"],
    ["moe.html", "Mixture-of-Experts and load balancing"],
    ["control.html", "Feedback, delay and stability"],
    ["controllers.html", "The balancers compared here"],
    ["setup.html", "How the experiments were run"],
    ["results.html", "Main results: 16 experts"],
    ["hardware.html", "Real delay on two H200 nodes"],
    ["comparison.html", "Against the 2026 controllers"],
    ["e64.html", "Scaling to 64 experts"],
    ["takeaways.html", "What it means, limits, questions"],
    ["glossary.html", "Glossary"],
  ];

  // ---------- theme ----------
  function setTheme(t) {
    if (t === "auto") document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", t);
    try { localStorage.setItem("theme", t); } catch (e) { /* storage unavailable */ }
  }
  try { const t = localStorage.getItem("theme"); if (t && t !== "auto") document.documentElement.setAttribute("data-theme", t); } catch (e) { /* ignore */ }

  function nav() {
    const here = location.pathname.split("/").pop() || "index.html";
    const el = document.querySelector("nav.side");
    if (!el) return;
    const items = PAGES.map(([href, t], i) =>
      `<li><a href="${href}" class="${href === here ? "on" : ""}"><span class="num">${i + 1}</span>${t}</a></li>`).join("");
    el.innerHTML = `<div class="brand">Delay-aware MoE load balancing</div>
      <div class="sub">COSC 738 HPC · Project 04 · explainer</div><ol>${items}</ol>
      <div class="theme">Theme: <button data-t="auto">auto</button><button data-t="light">light</button><button data-t="dark">dark</button></div>`;
    el.querySelectorAll("button[data-t]").forEach(b => b.onclick = () => { setTheme(b.dataset.t); redrawAll(); });
    const i = PAGES.findIndex(p => p[0] === here);
    const pg = document.querySelector(".pager");
    if (pg && i >= 0) {
      const prev = PAGES[i - 1], next = PAGES[i + 1];
      pg.innerHTML = (prev ? `<a href="${prev[0]}"><small>Previous</small>← ${prev[1]}</a>` : "<span></span>") +
        (next ? `<a href="${next[0]}" style="text-align:right"><small>Next</small>${next[1]} →</a>` : "<span></span>");
    }
  }

  // ---------- controllers: identity, names, colours ----------
  const CTRL = {
    da: { name: "Delay-aware (ours)", short: "Delay-aware", color: "--c-da" },
    fixed: { name: "Fixed rate (DeepSeek)", short: "Fixed 1e-3", color: "--c-fixed" },
    fixed3: { name: "Fixed rate, slower (3e-4)", short: "Fixed 3e-4", color: "--c-fixed3" },
    idbal: { name: "ID Balancing", short: "ID Balancing", color: "--c-idbal" },
    pidi: { name: "PID(I)", short: "PID(I)", color: "--c-pidi" },
    aux: { name: "Auxiliary loss", short: "Aux loss", color: "--c-aux" },
  };
  // the exact controller settings reported (chosen on tuning seed 10)
  const SPEC16 = { da: "delayaware:umax=0.001", fixed: "fixed:u=0.001", fixed3: "fixed:u=0.0003",
    idbal: "idbal:ki=0.001,kd=0.001", pidi: "pidi:k=0.003", aux: "aux:alpha=0.01" };
  const SPEC64 = { da: "delayaware:umax=0.001", fixed: "fixed:u=0.001", idbal: "idbal:ki=0.003,kd=0.003",
    pidi: "pidi:k=0.001", aux: "aux:alpha=0.01" };
  const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim() || "#888";

  // ---------- data helpers ----------
  const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
  const sd = a => a.length < 2 ? 0 : Math.sqrt(a.reduce((s, x) => s + (x - mean(a)) ** 2, 0) / (a.length - 1));
  /** rows -> {values, mean, sd, n} of `field` for rows matching pred */
  function pick(rows, pred, field) {
    const v = rows.filter(pred).sort((a, b) => (a.seed ?? 0) - (b.seed ?? 0)).map(r => r[field]).filter(x => x != null);
    return { values: v, mean: v.length ? mean(v) : null, sd: sd(v), n: v.length };
  }
  const f = (x, n = 3) => x == null ? "–" : (+x).toFixed(n);

  // ---------- svg helpers ----------
  const NS = "http://www.w3.org/2000/svg";
  function S(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function T(parent, x, y, txt, attrs = {}) {
    const e = S("text", Object.assign({ x, y }, attrs), parent); e.textContent = txt; return e;
  }
  const lin = (d0, d1, r0, r1) => v => r0 + (v - d0) / (d1 - d0 || 1) * (r1 - r0);
  function niceTicks(lo, hi, n = 5) {
    const span = hi - lo, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => span / s <= n) || 10 * mag;
    const out = []; for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function frame(el, w, h) {
    el.innerHTML = ""; el.classList.add("chart");
    const svg = S("svg", { viewBox: `0 0 ${w} ${h}`, role: "img" }, el);
    const tip = document.createElement("div"); tip.className = "tip"; el.appendChild(tip);
    return { svg, tip };
  }
  function showTip(el, tip, evt, html) {
    tip.innerHTML = html; tip.style.display = "block";
    const r = el.getBoundingClientRect();
    let x = evt.clientX - r.left + 14, y = evt.clientY - r.top + 12;
    if (x + tip.offsetWidth > r.width) x = evt.clientX - r.left - tip.offsetWidth - 14;
    tip.style.left = Math.max(0, x) + "px"; tip.style.top = y + "px";
  }
  function legend(el, items, kind = "line") {
    const d = document.createElement("div"); d.className = "legend";
    d.innerHTML = items.map(it => `<span><i class="${kind === "dot" ? "dot" : ""}" style="background:var(${it.color})"></i>${it.name}</span>`).join("");
    el.prepend(d);
  }
  function axes(svg, X, Y, o, m, W, H) {
    const g = S("g", {}, svg);
    for (const t of o.y.ticks) {
      S("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), style: "stroke:var(--grid)" }, g);
      T(g, m.l - 8, Y(t) + 4, (o.y.fmt || (v => v))(t), { "text-anchor": "end" });
    }
    S("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, style: "stroke:var(--axis)" }, g);
    for (const t of o.x.ticks) T(g, X(t), H - m.b + 17, (o.x.fmt || (v => v))(t), { "text-anchor": "middle" });
    if (o.x.label) T(g, (m.l + W - m.r) / 2, H - 4, o.x.label, { "text-anchor": "middle" });
    if (o.y.label) T(g, m.l, m.t - 10, o.y.label, { "text-anchor": "start" });
    return g;
  }

  // ---------- line chart (crosshair tooltip) ----------
  function line(el, o) {
    const W = o.width || 760, H = o.height || 300, m = Object.assign({ l: 52, r: o.labelRoom ?? 110, t: 28, b: 40 }, o.margin || {});
    const { svg, tip } = frame(el, W, H);
    const xs = o.series.flatMap(s => s.pts.map(p => p[0])), ys = o.series.flatMap(s => s.pts.map(p => p[1])).filter(v => v != null);
    const x0 = o.x.min ?? Math.min(...xs), x1 = o.x.max ?? Math.max(...xs);
    const y0 = o.y.min ?? Math.min(0, ...ys), y1 = o.y.max ?? Math.max(...ys) * 1.05;
    const X = lin(x0, x1, m.l, W - m.r), Y = lin(y0, y1, H - m.b, m.t);
    o.x.ticks = o.x.ticks || niceTicks(x0, x1, 6); o.y.ticks = o.y.ticks || niceTicks(y0, y1, 5);
    (o.bands || []).forEach(b => {
      S("rect", { x: X(b.x0), y: m.t, width: X(b.x1) - X(b.x0), height: H - m.b - m.t, style: "fill:var(--surface-2)" }, svg);
      if (b.label) T(svg, (X(b.x0) + X(b.x1)) / 2, m.t + 13, b.label, { "text-anchor": "middle" });
    });
    axes(svg, X, Y, o, m, W, H);
    (o.hlines || []).forEach(h => {
      S("line", { x1: m.l, x2: W - m.r, y1: Y(h.y), y2: Y(h.y), style: "stroke:var(--text-3);stroke-dasharray:4 4" }, svg);
      if (h.label) T(svg, h.left ? m.l + 6 : W - m.r - 4, Y(h.y) + (h.below ? 14 : -5), h.label, { "text-anchor": h.left ? "start" : "end" });
    });
    const clip = "c" + Math.random().toString(36).slice(2);
    S("rect", { x: m.l, y: m.t - 4, width: W - m.l - m.r, height: H - m.t - m.b + 4 }, S("clipPath", { id: clip }, svg));
    const ends = [];
    o.series.forEach(s => {
      const g = S("g", { "clip-path": `url(#${clip})` }, svg);
      (s.dots || []).forEach(([x, vals]) => vals.forEach(v =>
        S("circle", { cx: X(x), cy: Y(v), r: 3, style: `fill:var(${s.color});opacity:.4` }, g)));
      const pts = s.pts.filter(p => p[1] != null);
      const d = pts.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + "," + Y(p[1]).toFixed(1)).join("");
      S("path", { d, style: `fill:none;stroke:var(${s.color});stroke-width:${s.width || 2};stroke-linejoin:round;${s.dash ? "stroke-dasharray:" + s.dash : ""}` }, g);
      if (s.markers) pts.forEach(p => S("circle", { cx: X(p[0]), cy: Y(p[1]), r: 4.5, style: `fill:var(${s.color});stroke:var(--surface);stroke-width:2` }, g));
      if (o.directLabels !== false && pts.length) ends.push({ y: Y(pts[pts.length - 1][1]), x: X(pts[pts.length - 1][0]), s });
    });
    // direct labels, de-overlapped
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 14) ends[i].y = ends[i - 1].y + 14;
    ends.forEach(e => T(svg, e.x + 8, e.y + 4, e.s.name, { class: "lbl" }));
    if (o.series.length > 1 && o.legend !== false) legend(el, o.series);
    // crosshair
    const ch = S("line", { y1: m.t, y2: H - m.b, style: "stroke:var(--text-3);display:none" }, svg);
    const hot = S("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, style: "fill:transparent" }, svg);
    const allX = [...new Set(xs)].sort((a, b) => a - b);
    hot.addEventListener("mousemove", ev => {
      const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
      let best = allX[0]; for (const x of allX) if (Math.abs(X(x) - px) < Math.abs(X(best) - px)) best = x;
      ch.setAttribute("x1", X(best)); ch.setAttribute("x2", X(best)); ch.style.display = "";
      const rows = o.series.map(s => {
        const p = s.pts.reduce((a, q) => Math.abs(q[0] - best) < Math.abs(a[0] - best) ? q : a, s.pts[0]);
        return `<div><i style="background:var(${s.color})"></i>${s.name}: <b>${(o.y.tipFmt || (v => f(v, 3)))(p[1])}</b></div>`;
      }).join("");
      showTip(el, tip, ev, `<div class="t">${(o.x.tipFmt || o.x.fmt || (v => v))(best)}</div>${rows}`);
    });
    hot.addEventListener("mouseleave", () => { ch.style.display = "none"; tip.style.display = "none"; });
  }

  // ---------- dumbbell: value at A -> value at B per row ----------
  function dumbbell(el, o) {
    const rowH = 34, W = o.width || 760, m = { l: o.labelW || 190, r: 70, t: 30, b: 40 };
    const H = m.t + m.b + o.rows.length * rowH;
    const { svg, tip } = frame(el, W, H);
    const vals = o.rows.flatMap(r => [r.a, r.b, ...(r.aSeeds || []), ...(r.bSeeds || [])]).filter(v => v != null);
    const x0 = o.x.min ?? Math.min(...vals) * 0.9, x1 = o.x.max ?? Math.max(...vals) * 1.05;
    const X = lin(x0, x1, m.l, W - m.r);
    o.x.ticks = o.x.ticks || niceTicks(x0, x1, 6);
    for (const t of o.x.ticks) {
      S("line", { x1: X(t), x2: X(t), y1: m.t - 6, y2: H - m.b, style: "stroke:var(--grid)" }, svg);
      T(svg, X(t), H - m.b + 17, (o.x.fmt || (v => v))(t), { "text-anchor": "middle" });
    }
    if (o.x.label) T(svg, (m.l + W - m.r) / 2, H - 4, o.x.label, { "text-anchor": "middle" });
    o.rows.forEach((r, i) => {
      const y = m.t + i * rowH + rowH / 2, c = `var(${r.color})`;
      T(svg, m.l - 12, y + 4, r.label, { "text-anchor": "end", class: "lbl" });
      (r.aSeeds || []).forEach(v => S("circle", { cx: X(v), cy: y - 7, r: 2.5, style: `fill:${c};opacity:.35` }, svg));
      (r.bSeeds || []).forEach(v => S("circle", { cx: X(v), cy: y + 7, r: 2.5, style: `fill:${c};opacity:.35` }, svg));
      if (r.a != null && r.b != null) S("line", { x1: X(r.a), x2: X(r.b), y1: y, y2: y, style: `stroke:${c};stroke-width:2.5;opacity:.55` }, svg);
      if (r.a != null) S("circle", { cx: X(r.a), cy: y, r: 5.5, style: `fill:var(--surface);stroke:${c};stroke-width:2.2` }, svg);
      if (r.b != null) S("circle", { cx: X(r.b), cy: y, r: 5.5, style: `fill:${c};stroke:var(--surface);stroke-width:1.5` }, svg);
      const last = Math.max(r.a ?? -1e9, r.b ?? -1e9);
      if (r.b != null && r.a != null) { const dl = r.delta ?? (r.b - r.a); T(svg, X(last) + 10, y + 4, (dl >= 0 ? "+" : "") + f(dl, 3)); }
      const hot = S("rect", { x: 0, y: y - rowH / 2, width: W, height: rowH, style: "fill:transparent" }, svg);
      hot.addEventListener("mousemove", ev => showTip(el, tip, ev,
        `<div class="t">${r.label}</div>${o.aLabel}: <b>${f(r.a)}</b>${r.aSeeds ? " <span style='color:var(--text-3)'>(" + r.aSeeds.map(v => f(v)).join(", ") + ")</span>" : ""}` +
        `<br>${o.bLabel}: <b>${f(r.b)}</b>${r.bSeeds ? " <span style='color:var(--text-3)'>(" + r.bSeeds.map(v => f(v)).join(", ") + ")</span>" : ""}`));
      hot.addEventListener("mouseleave", () => tip.style.display = "none");
    });
    const lg = document.createElement("div"); lg.className = "legend";
    lg.innerHTML = `<span><i class="dot" style="background:var(--surface);border:2px solid var(--text-2);width:10px;height:10px"></i>${o.aLabel}</span>
      <span><i class="dot" style="background:var(--text-2)"></i>${o.bLabel}</span><span style="color:var(--text-3)">small dots = individual seeds · number = change</span>`;
    el.prepend(lg);
  }

  // ---------- strip: per-seed dots + mean bar per row ----------
  function strip(el, o) {
    const rowH = 30, W = o.width || 760, m = { l: o.labelW || 230, r: 64, t: 24, b: 40 };
    const H = m.t + m.b + o.rows.length * rowH;
    const { svg, tip } = frame(el, W, H);
    const vals = o.rows.flatMap(r => r.values);
    const x0 = o.x.min ?? Math.min(...vals) * 0.9, x1 = o.x.max ?? Math.max(...vals) * 1.05;
    const X = lin(x0, x1, m.l, W - m.r);
    o.x.ticks = o.x.ticks || niceTicks(x0, x1, 6);
    for (const t of o.x.ticks) {
      S("line", { x1: X(t), x2: X(t), y1: m.t - 6, y2: H - m.b, style: "stroke:var(--grid)" }, svg);
      T(svg, X(t), H - m.b + 17, (o.x.fmt || (v => v))(t), { "text-anchor": "middle" });
    }
    if (o.x.label) T(svg, (m.l + W - m.r) / 2, H - 4, o.x.label, { "text-anchor": "middle" });
    (o.vlines || []).forEach(v => {
      S("line", { x1: X(v.x), x2: X(v.x), y1: m.t - 10, y2: H - m.b, style: "stroke:var(--text-3);stroke-dasharray:4 4" }, svg);
      if (v.label) T(svg, X(v.x) + 4, m.t - 10, v.label);
    });
    o.rows.forEach((r, i) => {
      const y = m.t + i * rowH + rowH / 2, c = `var(${r.color})`, mu = mean(r.values);
      if (r.sep) S("line", { x1: 8, x2: W - 8, y1: y - rowH / 2, y2: y - rowH / 2, style: "stroke:var(--border)" }, svg);
      T(svg, m.l - 12, y + 4, r.label, { "text-anchor": "end", class: "lbl" });
      S("line", { x1: X(Math.min(...r.values)), x2: X(Math.max(...r.values)), y1: y, y2: y, style: `stroke:${c};stroke-width:2;opacity:.4` }, svg);
      r.values.forEach(v => S("circle", { cx: X(Math.min(Math.max(v, x0), x1)), cy: y, r: 4.5, style: `fill:${c};opacity:.75;stroke:var(--surface);stroke-width:1.5` }, svg));
      S("line", { x1: X(mu), x2: X(mu), y1: y - 9, y2: y + 9, style: `stroke:var(--text);stroke-width:2` }, svg);
      T(svg, W - m.r + 8, y + 4, f(mu, o.digits ?? 3));
      const hot = S("rect", { x: 0, y: y - rowH / 2, width: W, height: rowH, style: "fill:transparent" }, svg);
      hot.addEventListener("mousemove", ev => showTip(el, tip, ev,
        `<div class="t">${r.label}</div>mean <b>${f(mu, o.digits ?? 3)}</b><br>seeds: ${r.values.map(v => f(v, o.digits ?? 3)).join(", ")}${r.note ? "<br>" + r.note : ""}`));
      hot.addEventListener("mouseleave", () => tip.style.display = "none");
    });
  }

  // ---------- vertical bars (e.g. load per expert) ----------
  function bars(el, o) {
    const W = o.width || 760, H = o.height || 240, m = { l: 46, r: 16, t: 26, b: 40 };
    const { svg, tip } = frame(el, W, H);
    const y0 = o.y.min ?? 0, y1 = o.y.max ?? Math.max(...o.values) * 1.1;
    const Y = lin(y0, y1, H - m.b, m.t), n = o.values.length, bw = (W - m.l - m.r) / n;
    o.y.ticks = o.y.ticks || niceTicks(y0, y1, 4);
    for (const t of o.y.ticks) {
      S("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), style: "stroke:var(--grid)" }, svg);
      T(svg, m.l - 8, Y(t) + 4, (o.y.fmt || (v => v))(t), { "text-anchor": "end" });
    }
    if (o.y.label) T(svg, m.l, m.t - 10, o.y.label);
    o.values.forEach((v, i) => {
      const x = m.l + i * bw + 1, w = Math.max(1, bw - 2), top = Y(Math.max(v, y0));
      const over = o.over != null && v > o.over;
      S("path", { d: `M${x},${Y(y0)}V${top + 3}q0,-3 3,-3h${w - 6}q3,0 3,3V${Y(y0)}Z`, style: `fill:var(${over ? o.overColor : o.color})` }, svg);
      if (n <= 20) T(svg, x + w / 2, H - m.b + 15, String(i), { "text-anchor": "middle" });
      const hot = S("rect", { x: x - 1, y: m.t, width: bw, height: H - m.t - m.b, style: "fill:transparent" }, svg);
      hot.addEventListener("mousemove", ev => showTip(el, tip, ev, `<div class="t">expert ${i}</div><b>${f(v, 2)}×</b> its fair share`));
      hot.addEventListener("mouseleave", () => tip.style.display = "none");
    });
    (o.hlines || []).forEach(h => {
      S("line", { x1: m.l, x2: W - m.r, y1: Y(h.y), y2: Y(h.y), style: `stroke:var(--text-2);stroke-dasharray:${h.dash || "4 4"}` }, svg);
      T(svg, W - m.r - 2, Y(h.y) - 5, h.label, { "text-anchor": "end", class: "lbl" });
    });
    if (o.x && o.x.label) T(svg, (m.l + W - m.r) / 2, H - 4, o.x.label, { "text-anchor": "middle" });
  }

  // ---------- table ----------
  function table(el, cols, rows, opt = {}) {
    const th = cols.map(c => `<th>${c[0]}</th>`).join("");
    const tr = rows.map(r => `<tr class="${r._hl ? "hl" : ""}">` + cols.map(c => `<td>${typeof c[1] === "function" ? c[1](r) : r[c[1]]}</td>`).join("") + "</tr>").join("");
    el.innerHTML = `<div class="tblwrap"><table class="data"><thead><tr>${th}</tr></thead><tbody>${tr}</tbody></table></div>`;
  }
  const sw = k => `<span class="swatch" style="background:var(${CTRL[k].color})"></span>`;

  // ---------- redraw on theme change / resize-free (SVG scales) ----------
  const drawers = [];
  function draw(fn) { drawers.push(fn); fn(); }
  function redrawAll() { drawers.forEach(fn => fn()); }

  window.X = { nav, CTRL, SPEC16, SPEC64, css, pick, mean, sd, f, line, dumbbell, strip, bars, table, sw, draw, S, T };
  document.addEventListener("DOMContentLoaded", nav);
})();
