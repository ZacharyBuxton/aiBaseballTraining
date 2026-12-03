/* "Other visualizations": clean 2D charts from replay.json (top view, side view, barrel speed).
   Drawn when the section is opened, at the element's real size, so labels never collide. */
"use strict";
(function () {
  const root = document.getElementById("viz");
  if (!root) return;
  const C = { ink: "#0b1630", ink2: "#4b5672", ink3: "#7a849b", grid: "#e6e9f0", axis: "#c9cfdb",
              navy: "#00205b", pink: "#f2378e", pinkSoft: "rgba(242,55,142,.45)", blue: "#13b5ea" };
  const FONT = '-apple-system,BlinkMacSystemFont,"SF Pro Text","Helvetica Neue",Barlow,sans-serif';
  let data = null, drawn = false;

  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const unit = a => mul(a, 1 / Math.hypot(...a));
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

  function niceTicks(lo, hi, n) {
    const span = hi - lo || 1, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= raw);
    const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(6));
    return out;
  }
  function canvas(el) {
    const dpr = Math.min(2, window.devicePixelRatio || 1), r = el.getBoundingClientRect();
    el.width = Math.round(r.width * dpr); el.height = Math.round(r.height * dpr);
    const g = el.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return [r.width, r.height, g];
  }
  // generic chart frame: equal scale for spatial views, free scale for time series
  function frame(el, xs, ys, opt) {
    const [w, h, g] = canvas(el);
    const m = { l: 48, r: 14, t: 12, b: 38 };
    let [x0, x1] = [Math.min(...xs), Math.max(...xs)], [y0, y1] = [Math.min(...ys), Math.max(...ys)];
    if (opt.zeroY) y0 = Math.min(0, y0);
    const pad = (a, b) => { const p = (b - a || 1) * .08; return [a - p, b + p]; };
    [x0, x1] = pad(x0, x1); [y0, y1] = pad(y0, y1);
    const pw = w - m.l - m.r, ph = h - m.t - m.b;
    if (opt.equal) {                                   // metres look like metres
      const s = Math.min(pw / (x1 - x0), ph / (y1 - y0)), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
      x0 = cx - pw / s / 2; x1 = cx + pw / s / 2; y0 = cy - ph / s / 2; y1 = cy + ph / s / 2;
    }
    const X = v => m.l + (v - x0) / (x1 - x0) * pw, Y = v => m.t + (1 - (v - y0) / (y1 - y0)) * ph;
    g.font = `500 11px ${FONT}`; g.lineWidth = 1;
    for (const v of niceTicks(y0, y1, 4)) {
      g.strokeStyle = C.grid; g.beginPath(); g.moveTo(m.l, Y(v)); g.lineTo(w - m.r, Y(v)); g.stroke();
      g.fillStyle = C.ink3; g.textAlign = "right"; g.textBaseline = "middle"; g.fillText(fmt(v), m.l - 8, Y(v));
    }
    for (const v of niceTicks(x0, x1, Math.max(3, Math.floor(pw / 90)))) {
      g.strokeStyle = C.grid; g.beginPath(); g.moveTo(X(v), m.t); g.lineTo(X(v), h - m.b); g.stroke();
      g.fillStyle = C.ink3; g.textAlign = "center"; g.textBaseline = "top"; g.fillText(fmt(v), X(v), h - m.b + 6);
    }
    g.strokeStyle = C.axis; g.beginPath(); g.moveTo(m.l, h - m.b); g.lineTo(w - m.r, h - m.b); g.stroke();
    g.fillStyle = C.ink2; g.font = `600 11px ${FONT}`; g.textAlign = "right"; g.textBaseline = "alphabetic";
    g.fillText(opt.xLabel, w - m.r, h - 4);
    g.save(); g.translate(12, m.t); g.rotate(-Math.PI / 2); g.textAlign = "right"; g.fillText(opt.yLabel, 0, 0); g.restore();
    return { g, X, Y, w, h, m };
  }
  const fmt = v => Math.abs(v) < 1e-9 ? "0" : (Math.abs(v) >= 10 ? v.toFixed(0) : String(+v.toFixed(2)));

  function path(g, pts, X, Y, est, brk) {               // solid where camera-tracked, dashed where IMU-filled
    for (let i = 1; i < pts.length; i++) {
      if (brk[i]) continue;
      const e = est[i] || est[i - 1];
      g.strokeStyle = e ? C.pinkSoft : C.pink; g.lineWidth = e ? 2 : 2.6; g.setLineDash(e ? [5, 4] : []);
      g.beginPath(); g.moveTo(X(pts[i - 1][0]), Y(pts[i - 1][1])); g.lineTo(X(pts[i][0]), Y(pts[i][1])); g.stroke();
    }
    g.setLineDash([]);
  }
  function bat(g, knob, tip, X, Y) {
    g.strokeStyle = C.navy; g.lineWidth = 5; g.lineCap = "round";
    g.beginPath(); g.moveTo(X(knob[0]), Y(knob[1])); g.lineTo(X(tip[0]), Y(tip[1])); g.stroke();
    g.fillStyle = C.navy; g.beginPath(); g.arc(X(knob[0]), Y(knob[1]), 4, 0, 7); g.fill();
  }
  function label(g, text, x, y) {
    g.font = `600 11px ${FONT}`; const w = g.measureText(text).width + 12;
    g.fillStyle = "rgba(255,255,255,.92)"; g.beginPath(); g.roundRect(x, y - 10, w, 20, 6); g.fill();
    g.fillStyle = C.ink; g.textAlign = "left"; g.textBaseline = "middle"; g.fillText(text, x + 6, y);
  }

  function draw() {
    const F = data.frames, up = unit(data.up), right = unit(add([1, 0, 0], mul(up, -up[0]))), fwd = cross(up, right);
    const o = F[0].knob, W = p => { const q = sub(p, o); return [dot(q, right), dot(q, fwd), dot(q, up)]; };
    const ss = F.map(f => W(add(f.knob, mul(f.axis, data.sweet_spot_s_m))));
    const est = F.map(f => f.source !== "camera_supported");
    const dt = (F[F.length - 1].t - F[0].t) / (F.length - 1);
    const brk = F.map((f, i) => i > 0 && f.t - F[i - 1].t > 3 * dt);
    const kc = data.t_contact == null ? -1 : F.reduce((b, f, i) => Math.abs(f.t - data.t_contact) < Math.abs(F[b].t - data.t_contact) ? i : b, 0);
    const batAt = k => [W(F[k].knob), W(add(F[k].knob, mul(F[k].axis, data.length_m)))];
    const contactName = data.contact_detected ? "contact" : "swing peak";
    // Swing-aligned axes (works for a side or front camera): X' = horizontal direction the
    // sweet spot travels at contact/peak, Y' = horizontal perpendicular, Z = up.
    const kRef = kc >= 0 ? kc : F.reduce((b, f, i) => (f.speed || 0) > (F[b].speed || 0) ? i : b, 0);
    const a0 = ss[Math.max(0, kRef - 3)], a1 = ss[Math.min(ss.length - 1, kRef + 3)];
    let dx = a1[0] - a0[0], dy = a1[1] - a0[1]; const dn = Math.hypot(dx, dy) || 1; dx /= dn; dy /= dn;
    const S = p => [p[0] * dx + p[1] * dy, -p[0] * dy + p[1] * dx, p[2]];
    const ssA = ss.map(S);

    // top view: X (right) vs Y (forward)
    let el = root.querySelector('[data-chart="top"] canvas');
    let pts = ssA.map(p => [p[0], p[1]]);
    let extra = kc >= 0 ? batAt(kc).map(S).map(p => [p[0], p[1]]) : [];
    let f = frame(el, [...pts, ...extra].map(p => p[0]), [...pts, ...extra].map(p => p[1]), { equal: true, xLabel: "along swing (m)", yLabel: "across (m)" });
    path(f.g, pts, f.X, f.Y, est, brk);
    if (kc >= 0) bat(f.g, extra[0], extra[1], f.X, f.Y);

    // side view: Y (forward) vs Z (height) - shows the swing plane and the attack angle
    el = root.querySelector('[data-chart="side"] canvas');
    pts = ssA.map(p => [p[0], p[2]]);
    extra = kc >= 0 ? batAt(kc).map(S).map(p => [p[0], p[2]]) : [];
    f = frame(el, [...pts, ...extra].map(p => p[0]), [...pts, ...extra].map(p => p[1]), { equal: true, xLabel: "along swing (m)", yLabel: "Height (m)" });
    path(f.g, pts, f.X, f.Y, est, brk);
    if (kc >= 0) bat(f.g, extra[0], extra[1], f.X, f.Y);

    // barrel speed over time (camera-supported samples only)
    el = root.querySelector('[data-chart="speed"] canvas');
    const sp = F.map((fr, i) => [fr.t, fr.speed, brk[i]]).filter(p => p[1] != null);
    if (!sp.length) {
      const [w, h, g] = canvas(el); g.font = `500 13px ${FONT}`; g.fillStyle = C.ink3; g.textAlign = "center";
      g.fillText("Speed unavailable: not enough camera support during the swing", w / 2, h / 2); return;
    }
    f = frame(el, F.map(fr => fr.t), sp.map(p => p[1]), { zeroY: true, xLabel: "Time from swing start (s)", yLabel: "Barrel speed (mph)" });
    const g = f.g;
    const grad = g.createLinearGradient(0, f.m.t, 0, f.h - f.m.b);
    grad.addColorStop(0, "rgba(19,181,234,.22)"); grad.addColorStop(1, "rgba(19,181,234,0)");
    g.fillStyle = grad; g.beginPath(); g.moveTo(f.X(sp[0][0]), f.Y(0));
    sp.forEach(p => g.lineTo(f.X(p[0]), f.Y(p[1]))); g.lineTo(f.X(sp[sp.length - 1][0]), f.Y(0)); g.closePath(); g.fill();
    g.strokeStyle = C.navy; g.lineWidth = 2.4; g.lineJoin = "round"; g.beginPath(); let open = false;
    sp.forEach(p => { if (p[2]) open = false; open ? g.lineTo(f.X(p[0]), f.Y(p[1])) : g.moveTo(f.X(p[0]), f.Y(p[1])); open = true; });
    g.stroke();
    const peak = sp.reduce((a, b) => b[1] > a[1] ? b : a);
    g.fillStyle = C.navy; g.beginPath(); g.arc(f.X(peak[0]), f.Y(peak[1]), 4, 0, 7); g.fill();
    label(g, `Peak ${peak[1].toFixed(1)} mph`, Math.min(f.X(peak[0]) + 10, f.w - f.m.r - 110), Math.max(f.m.t + 10, f.Y(peak[1])));
    if (data.t_contact != null) {
      g.strokeStyle = C.ink3; g.setLineDash([3, 4]); g.lineWidth = 1;
      g.beginPath(); g.moveTo(f.X(data.t_contact), f.m.t); g.lineTo(f.X(data.t_contact), f.h - f.m.b); g.stroke(); g.setLineDash([]);
      g.fillStyle = C.ink2; g.font = `600 11px ${FONT}`; g.textAlign = "right"; g.fillText(contactName, f.X(data.t_contact) - 5, f.h - f.m.b - 8);
    }
  }

  async function show() {
    if (!data) {
      try { const r = await fetch(root.dataset.url); data = await r.json(); }
      catch (e) { root.querySelector(".viz-status").textContent = "Could not load the swing data."; return; }
    }
    root.querySelector(".viz-status").hidden = true;
    requestAnimationFrame(draw); drawn = true;
  }
  const details = root.closest("details");
  if (details) details.addEventListener("toggle", () => { if (details.open) show(); });
  if (!details || details.open) show();
  addEventListener("resize", () => { if (drawn && (!details || details.open)) draw(); });
})();
