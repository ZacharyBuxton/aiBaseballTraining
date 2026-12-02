/* Animated 3D swing replay: the bat sweeps along its path and draws the line as it goes.
   Same camera-led poses as replay.csv / swing.png; no browser-side gap filling. */
"use strict";
(async function () {
  const box = document.getElementById("replay");
  if (!box) return;
  const status = box.querySelector(".replay-status");
  const C = { pink: "#f2378e", pinkSoft: "rgba(242,55,142,", fg: "#f3eff1", bat: "#d9d2d6", muted: "#a99ea6",
              faint: "#6f6570", line: "#3b3238", grid: "rgba(255,255,255,0.055)", amber: "#f0b54c" };
  let data;
  try {
    const r = await fetch(box.dataset.url);
    if (!r.ok) throw new Error("Replay download failed");
    data = await r.json();
    if (!data.frames || data.frames.length < 2) throw new Error("No replay poses available");
  } catch (e) { status.textContent = e.message; return; }
  status.remove();

  // ---------- geometry: display axes X camera-right (levelled), Y forward, Z up; origin = first knob
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const unit = a => mul(a, 1 / Math.hypot(...a));
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const up = unit(data.up), right = unit(add([1, 0, 0], mul(up, -up[0]))), fwd = cross(up, right);
  const F = data.frames, origin = F[0].knob;
  const W = p => { const q = sub(p, origin); return [dot(q, right), dot(q, fwd), dot(q, up)]; };
  const at = (f, s) => W(add(f.knob, mul(f.axis, s)));
  const L = data.length_m, S = data.sweet_spot_s_m;
  const bands = Object.values(data.marker_s_m || {});
  const P = F.map(f => ({ t: f.t, knob: W(f.knob), tip: at(f, L), ss: at(f, S), bands: bands.map(s => at(f, s)),
                          est: f.source !== "camera_supported", conf: f.confidence ?? 1, speed: f.speed,
                          raw: f }));
  const dtMed = (P[P.length - 1].t - P[0].t) / (P.length - 1);
  const brk = P.map((p, i) => i > 0 && p.t - P[i - 1].t > 3 * dtMed);   // hidden poses: break the line
  const pts = P.flatMap(p => [p.knob, p.tip]);
  const lo = [0, 1, 2].map(i => Math.min(...pts.map(p => p[i])));
  const hi = [0, 1, 2].map(i => Math.max(...pts.map(p => p[i])));
  const ctr = lo.map((v, i) => (v + hi[i]) / 2);
  const radius = Math.max(.5, ...[0, 1, 2].map(i => (hi[i] - lo[i]) / 2)) * 1.15;
  const t0 = P[0].t, t1 = P[P.length - 1].t, tC = data.t_contact;

  // ---------- view
  const canvas = box.querySelector("canvas.view"), ctx = canvas.getContext("2d");
  const VIEWS = { iso: [-0.95, 0.32], xy: [0, Math.PI / 2 - 1e-3], xz: [0, 0], yz: [Math.PI / 2, 0] };
  let [yaw, pitch] = VIEWS.iso, zoom = 1;
  const project = (p, w, h) => {
    const q = sub(p, ctr);
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x = q[0] * cy + q[1] * sy, yv = -q[0] * sy + q[1] * cy;   // rotate about Z
    const depth = yv * cp + q[2] * sp, z = -yv * sp + q[2] * cp;     // tilt
    const camD = radius * 4.2 / zoom, f = Math.min(w, h) * 0.5 / radius * zoom * 0.92;
    const k = camD / (camD + depth);
    return [w / 2 + x * f * k, h / 2 - z * f * k, k];
  };
  function size(c) {
    const dpr = Math.min(2, window.devicePixelRatio || 1), r = c.getBoundingClientRect();
    if (c.width !== Math.round(r.width * dpr) || c.height !== Math.round(r.height * dpr)) {
      c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr);
    }
    const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    return [r.width, r.height, g];
  }

  // ---------- state
  const slider = box.querySelector("input[type=range]"), playBtn = box.querySelector(".play");
  const rateSel = box.querySelector(".rate"), viewSel = box.querySelector(".replay-view");
  const timeEl = box.querySelector(".time"), coords = box.querySelector(".replay-coordinates");
  const plot = box.querySelector("canvas.speedplot");
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let t = t0, playing = false, lastNow = 0;
  const idxAt = tt => { let a = 0, b = P.length - 1; while (b - a > 1) { const m = (a + b) >> 1; (P[m].t <= tt ? a = m : b = m); } return a; };
  const fmt = v => (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(3);

  function segment(g, w, h, a, b, style, width, dash, alpha) {
    const A = project(a, w, h), B = project(b, w, h);
    g.globalAlpha = alpha; g.strokeStyle = style; g.lineWidth = width; g.setLineDash(dash);
    g.beginPath(); g.moveTo(A[0], A[1]); g.lineTo(B[0], B[1]); g.stroke();
  }
  function drawBat(g, w, h, p, alpha, main) {
    const K = project(p.knob, w, h), T = project(p.tip, w, h);
    const s = (K[2] + T[2]) / 2, ux = T[0] - K[0], uy = T[1] - K[1], len = Math.hypot(ux, uy) || 1;
    const nx = -uy / len, ny = ux / len, wHandle = 2.2 * s, wBarrel = 6.5 * s;
    const H = [K[0] + ux * .42, K[1] + uy * .42];                       // taper from handle to barrel
    g.globalAlpha = alpha; g.setLineDash([]);
    g.fillStyle = main ? C.bat : C.muted;
    g.beginPath();
    g.moveTo(K[0] + nx * wHandle, K[1] + ny * wHandle);
    g.lineTo(H[0] + nx * wHandle, H[1] + ny * wHandle);
    g.lineTo(T[0] + nx * wBarrel, T[1] + ny * wBarrel);
    g.arc(T[0], T[1], wBarrel, Math.atan2(ny, nx), Math.atan2(-ny, -nx), true);
    g.lineTo(H[0] - nx * wHandle, H[1] - ny * wHandle);
    g.lineTo(K[0] - nx * wHandle, K[1] - ny * wHandle);
    g.closePath(); g.fill();
    g.beginPath(); g.arc(K[0], K[1], 4.2 * s, 0, 2 * Math.PI); g.fill();   // knob
    if (!main) return;
    g.strokeStyle = C.pink; g.lineCap = "butt";
    for (const b of p.bands) {                                             // the pink tape bands
      const B = project(b, w, h), fr = Math.hypot(B[0] - K[0], B[1] - K[1]) / len;
      const half = (wHandle + (wBarrel - wHandle) * Math.max(0, (fr - .42) / .58)) + 1;
      g.lineWidth = 4 * s; g.beginPath();
      g.moveTo(B[0] + nx * half, B[1] + ny * half); g.lineTo(B[0] - nx * half, B[1] - ny * half); g.stroke();
    }
    g.lineCap = "round";
  }

  function render() {
    const [w, h, g] = size(canvas);
    g.clearRect(0, 0, w, h); g.lineCap = "round"; g.lineJoin = "round";
    // floor grid under the swing (a measuring surface, 25 cm squares)
    const zf = lo[2] - .05, step = .25, n = Math.ceil(radius / step) + 1;
    for (let i = -n; i <= n; i++) {
      const a = ctr[0] + i * step, b = ctr[1] + i * step;
      segment(g, w, h, [a, ctr[1] - n * step, zf], [a, ctr[1] + n * step, zf], C.grid, 1, [], 1);
      segment(g, w, h, [ctr[0] - n * step, b, zf], [ctr[0] + n * step, b, zf], C.grid, 1, [], 1);
    }
    // full path, faint: the outline the bat is about to trace
    for (let i = 1; i < P.length; i++) if (!brk[i]) segment(g, w, h, P[i - 1].ss, P[i].ss, C.line, 2, [], 1);
    const k = idxAt(t);
    // trail up to the playhead: solid where camera-tracked, dashed and fading where IMU-filled
    for (let i = 1; i <= k; i++) {
      if (brk[i]) continue;
      const e = P[i].est || P[i - 1].est;
      segment(g, w, h, P[i - 1].ss, P[i].ss, C.pink, e ? 2.2 : 3.2, e ? [5, 5] : [],
              e ? .3 + .55 * Math.min(P[i].conf, P[i - 1].conf) : 1);
    }
    // contact marker
    if (tC != null && t >= tC) {
      const c = P[idxAt(tC)], Q = project(c.ss, w, h);
      g.globalAlpha = 1; g.setLineDash([]); g.strokeStyle = C.fg; g.lineWidth = 2;
      g.beginPath(); g.arc(Q[0], Q[1], 9, 0, 2 * Math.PI); g.stroke();
    }
    // motion ghosts, then the bat
    const visible = !(k + 1 < P.length && brk[k + 1] && t > P[k].t + 1.5 * dtMed);
    if (visible) {
      for (let j = 4; j >= 1; j--) {
        const gi = idxAt(t - j * 0.006);
        if (gi < k && !brk.slice(gi + 1, k + 1).some(Boolean)) drawBat(g, w, h, P[gi], .07 * (5 - j), false);
      }
      drawBat(g, w, h, P[k], P[k].est ? .55 + .45 * P[k].conf : 1, true);
    }
    g.globalAlpha = 1; g.setLineDash([]);
    // HUD
    const p = P[k];
    timeEl.textContent = (t >= 0 ? "" : "−") + Math.abs(t).toFixed(3) + " s";
    g.font = "500 13px Barlow, system-ui, sans-serif"; g.fillStyle = C.muted;
    g.fillText(!visible ? "Tracking gap: pose hidden" : p.est ? "IMU-filled pose" : "Camera-tracked pose", 16, 24);
    if (p.speed != null) { g.fillStyle = C.fg; g.font = "700 28px 'Barlow Condensed', system-ui"; g.fillText(p.speed.toFixed(1) + " mph", 16, 56); }
    coords.textContent = visible
      ? `knob   X ${fmt(p.knob[0])}  Y ${fmt(p.knob[1])}  Z ${fmt(p.knob[2])} m\nbarrel X ${fmt(p.tip[0])}  Y ${fmt(p.tip[1])}  Z ${fmt(p.tip[2])} m`
      : "pose hidden: no camera pose within the fill limit";
    slider.value = Math.round((t - t0) / (t1 - t0) * 1000);
    renderPlot();
  }

  function renderPlot() {
    const [w, h, g] = size(plot);
    g.clearRect(0, 0, w, h);
    const sp = P.filter(p => p.speed != null);
    const vmax = Math.max(10, ...sp.map(p => p.speed)) * 1.12;
    const X = tt => 48 + (tt - t0) / (t1 - t0) * (w - 64), Y = v => h - 28 - v / vmax * (h - 46);
    g.font = "500 12px Barlow, system-ui"; g.fillStyle = C.faint; g.strokeStyle = C.grid; g.lineWidth = 1;
    for (let v = 0; v <= vmax; v += vmax > 60 ? 20 : 10) {
      g.beginPath(); g.moveTo(48, Y(v)); g.lineTo(w - 16, Y(v)); g.stroke(); g.fillText(String(v), 14, Y(v) + 4);
    }
    g.fillText("mph", 14, 16); g.fillText("time from swing start (s)", w - 170, h - 8);
    const line = (upto, color, width) => {
      g.strokeStyle = color; g.lineWidth = width; g.beginPath(); let open = false;
      for (let i = 0; i < P.length && P[i].t <= upto; i++) {
        const p = P[i];
        if (p.speed == null || brk[i]) { open = false; continue; }
        open ? g.lineTo(X(p.t), Y(p.speed)) : g.moveTo(X(p.t), Y(p.speed)); open = true;
      }
      g.stroke();
    };
    line(t1, C.line, 2); line(t, C.pink, 2.5);
    if (tC != null) { g.strokeStyle = C.muted; g.setLineDash([3, 4]); g.beginPath(); g.moveTo(X(tC), 10); g.lineTo(X(tC), h - 28); g.stroke(); g.setLineDash([]); g.fillStyle = C.muted; g.fillText("contact", X(tC) + 5, 22); }
    g.strokeStyle = C.fg; g.lineWidth = 1.5; g.beginPath(); g.moveTo(X(t), 8); g.lineTo(X(t), h - 28); g.stroke();
    if (!sp.length) { g.fillStyle = C.muted; g.fillText("Speed unavailable: not enough camera support during the swing", 56, h / 2); }
  }

  // ---------- transport
  const setPlay = on => {
    playing = on;
    playBtn.querySelector("span").textContent = on ? "Pause" : (t >= t1 ? "Replay" : "Play");
    playBtn.setAttribute("aria-label", on ? "Pause" : "Play");
    playBtn.querySelector("svg").innerHTML = on ? '<path d="M6 4.5h3v11H6zM11 4.5h3v11h-3z" fill="currentColor"/>'
                                                : '<path d="M6 4.5v11l9-5.5z" fill="currentColor"/>';
    if (on) { lastNow = performance.now(); requestAnimationFrame(loop); }
  };
  function loop(now) {
    if (!playing) return;
    t = Math.min(t1, t + (now - lastNow) / 1000 * Number(rateSel.value)); lastNow = now;
    render();
    if (t >= t1) return setPlay(false);
    requestAnimationFrame(loop);
  }
  playBtn.addEventListener("click", () => { if (t >= t1) t = t0; setPlay(!playing); });
  slider.addEventListener("input", () => { setPlay(false); t = t0 + slider.value / 1000 * (t1 - t0); render(); });
  viewSel.addEventListener("change", () => { [yaw, pitch] = VIEWS[viewSel.value]; render(); });
  box.addEventListener("keydown", e => {
    if (e.key === " " && e.target.tagName !== "SELECT") { e.preventDefault(); playBtn.click(); }
  });
  let drag = null;
  canvas.addEventListener("pointerdown", e => { drag = [e.clientX, e.clientY, yaw, pitch]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", e => {
    if (!drag) return;
    yaw = drag[2] - (e.clientX - drag[0]) * .008;
    pitch = Math.max(-1.45, Math.min(1.5, drag[3] + (e.clientY - drag[1]) * .008));
    render();
  });
  canvas.addEventListener("pointerup", () => { drag = null; });
  canvas.addEventListener("wheel", e => { e.preventDefault(); zoom = Math.max(.5, Math.min(4, zoom * Math.exp(-e.deltaY * .0012))); render(); }, { passive: false });
  addEventListener("resize", render);
  if (document.fonts) document.fonts.ready.then(render);
  if (reduce) { t = t1; render(); setPlay(false); } else { render(); setTimeout(() => setPlay(true), 400); }
})();
