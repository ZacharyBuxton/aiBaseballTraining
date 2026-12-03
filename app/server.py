"""
server.py -- a small web app for recording and reviewing swings (Python standard library only).

    python3 run_app.py                 # then open http://<orin-ip>:8000 from any browser

Pages: /  (record / simulate / update, swing list)   /swing/<id>  (render + angles + downloads)
API:   GET /api/status  /api/swings          POST /api/start  /api/stop  /api/demo
       POST /api/update  /api/delete/<id>    GET /files/<id>/<name>
"""

from __future__ import annotations

import html
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

from .backend import SWINGS, Backend, git_info, git_pull

# Fixed content types: on Windows, mimetypes reads the registry, which can report wrong types
TYPES = {".png": "image/png", ".mp4": "video/mp4", ".json": "application/json",
         ".csv": "text/csv; charset=utf-8", ".jsonl": "text/plain; charset=utf-8",
         ".txt": "text/plain; charset=utf-8", ".log": "text/plain; charset=utf-8"}
STATIC_TYPES = {".css": "text/css; charset=utf-8", ".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8"}

ICON = ('<svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true">'
        '<circle cx="14" cy="14" r="11.5" fill="none" stroke="currentColor" stroke-width="2.2"/>'
        '<path d="M8.6 5.6c2.6 2.4 3.9 5.2 3.9 8.4s-1.3 6-3.9 8.4M19.4 5.6c-2.6 2.4-3.9 5.2-3.9 8.4s1.3 6 3.9 8.4" '
        'fill="none" stroke="var(--pink)" stroke-width="2" stroke-linecap="round" stroke-dasharray="2.2 2.4"/></svg>')
ARROW = ('<svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true"><path d="M12.5 4.5 7 10l5.5 5.5" '
         'fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>')


def _head(title):
    return ('<!doctype html><html lang=en><head><meta charset=utf-8>'
            '<meta name=viewport content="width=device-width,initial-scale=1">'
            '<meta name=theme-color content="#f6f4f2">'
            f'<title>{title}</title><link rel=preload href="/static/fonts/barlow-condensed-latin-700-normal.woff2" '
            'as=font type="font/woff2" crossorigin><link rel=stylesheet href="/static/app.css"></head><body>'
            '<header class=top><div class=wrap><a class=brand href="/" aria-label="AI Baseball Training home">' + ICON +
            '<span>AI Baseball <b>Training</b></span></a><span class=spacer></span>'
            '<span class=code id=git></span></div></header>')


INDEX = _head("AI Baseball Training") + """
<main class=wrap>
<div class=console>
  <section class="panel capture" aria-label="Capture">
    <div class=state id=state data-s=idle role=status aria-live=polite><i></i><span>Ready</span></div>
    <p class=message id=msg>Connecting to the Jetson…</p>
    <div class=actions>
      <button class="btn primary" id=start onclick="post('/api/start')">Start continuous capture</button>
      <button class=btn id=stop onclick="post('/api/stop')" disabled>Stop</button>
      <button class="btn ghost" id=demo onclick="post('/api/demo')">Simulate swing</button>
    </div>
    <div class=options>
      <label class="field wide">Capture
        <select id=captureKind onchange="tick()">
          <option value="triggered">Continuous: IMU trigger, 1.5 s before + 1.5 s after</option>
          <option value="clip">Manual test clip</option></select></label>
      <label class=field>Camera
        <select id=captureMode>
          <option value="120fps">High FPS · 960×600 · 120 FPS</option>
          <option value="1080p60">High quality · 1920×1080 · 60 FPS</option></select></label>
      <label class=field>Test clip length
        <select id=captureSeconds><option value="5">5 seconds</option><option value="10">10 seconds</option></select></label>
    </div>
  </section>
  <section class="panel sensors" aria-labelledby=sys-label>
    <h2 id=sys-label>Sensors</h2>
    <dl class=health>
      <div><dt>IMU</dt><dd id=imu><span class=dot></span>Not running</dd></div>
      <div><dt>IMU gaps &gt; 10 ms</dt><dd id=imugaps>–</dd></div>
      <div><dt>Camera frames</dt><dd id=camframes>–</dd></div>
      <div><dt>Trigger buffer</dt><dd id=ring>–</dd></div>
    </dl>
    <p class=trigger id=trigger></p>
    <div class=actions><button class="btn ghost" id=update onclick="update()">
      <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" aria-hidden="true"><path d="M16 10a6 6 0 1 1-1.8-4.3M16 3.5v3.4h-3.4"/></svg>
      Update from GitHub</button></div>
  </section>
</div>

<section class=list aria-labelledby=list-label>
  <div class=list-head><h2 id=list-label>Swings</h2><span class="muted small" id=count></span></div>
  <div class=table><table><thead><tr><th>Time</th><th class=num>Attack angle</th><th class=num>Vertical bat angle</th>
    <th class="num hide">Bat speed</th><th class=hide>Tracking</th></tr></thead>
    <tbody id=swings><tr><td colspan=5 class=empty>Loading swings…</td></tr></tbody></table></div>
</section>
<details class=log><summary>Activity log</summary><pre id=log></pre></details>
</main>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const deg=v=>v==null?'<span class=muted>–</span>':(v>0?'+':v<0?'−':'')+Math.abs(v).toFixed(1)+'<span class=dg>°</span>';
const mph=v=>v==null?'<span class=muted>–</span>':v.toFixed(1)+'<span>mph</span>';
let last='';
async function post(u){
  const body=u==='/api/start'?JSON.stringify({capture_mode:$('captureMode').value,capture_kind:$('captureKind').value,seconds:Number($('captureSeconds').value)}):'{}';
  if(u==='/api/stop'){$('stop').disabled=true;$('stop').textContent='Stopping…';}
  try{const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body});const j=await r.json();
    if(j.message)$('msg').textContent=j.message;}catch(e){$('msg').textContent='Could not reach the Jetson. Is run_app.py still running?'}
  tick();
}
async function update(){
  if(!confirm('Pull the latest code from GitHub and restart the app?'))return;
  $('msg').textContent='Updating from GitHub…';
  const r=await fetch('/api/update',{method:'POST'});const j=await r.json();
  $('msg').textContent=(j.output||j.message||'').trim();setTimeout(()=>location.reload(),4500);
}
function stateOf(s){
  if(s.mode==='processing')return['processing','Processing'];
  if(s.mode==='demo')return['processing','Simulating'];
  if(s.mode!=='hardware')return[s.busy?'processing':'idle',s.busy?'Processing':'Ready'];
  if(s.capture_kind==='clip')return['live','Recording'];
  const r=(s.ring||'').toLowerCase();
  if(r.startsWith('triggered'))return['triggered','Swing captured'];
  if(r.startsWith('armed'))return['armed','Armed · swing'];
  return['live','Warming up'];
}
function tag(st){
  st=st||'';const c=st==='ok'?'ok':/fail|error/i.test(st)?'bad':st?'warn':'';
  const t=st==='ok'?'Good':st.startsWith('saved')?'Review tracking':st;return `<span class="tag ${c}">${esc(t)}</span>`;
}
async function tick(){
  try{
    const s=await (await fetch('/api/status')).json();
    const [k,label]=stateOf(s);const el=$('state');el.dataset.s=k;el.querySelector('span').textContent=label;
    $('msg').textContent=s.message||'';
    $('git').textContent=s.git&&s.git.commit?`Code ${s.git.commit} · ${s.git.date}`:'';
    $('git').title=s.git?s.git.subject:'';
    const imu=s.imu;
    $('imu').innerHTML=imu?`<span class="dot ${imu.state}"></span>${esc(imu.text)}`:'<span class=dot></span>Not running';
    if(imu&&imu.parser)$('imu').title=imu.parser;
    $('imugaps').textContent=imu?`${imu.gaps_over_10ms}${imu.largest_gap_ms?` · longest ${imu.largest_gap_ms.toFixed(0)} ms`:''}${imu.clock_restarts?` · ${imu.clock_restarts} restart(s)`:''}`:'–';
    $('camframes').textContent=s.frames&&s.frames.camera?s.frames.camera.toLocaleString():'–';
    $('ring').textContent=s.ring||'–';
    $('trigger').textContent=s.trigger?'Trigger: '+s.trigger:'';
    const idle=s.mode==='idle'&&!s.busy;
    // Look elements up by id: a bare `stop` is the browser's window.stop(), not the button.
    const kind=$('captureKind').value, stopping=s.mode==='hardware'&&/^stopping/i.test(s.message||'');
    $('captureMode').disabled=$('captureKind').disabled=!idle;$('captureSeconds').disabled=!idle||kind!=='clip';
    $('start').textContent=kind==='triggered'?'Start continuous capture':'Record test clip';
    $('start').disabled=!idle;$('demo').disabled=!idle;$('update').disabled=!idle;
    $('stop').disabled=s.mode!=='hardware'||stopping;$('stop').textContent=stopping?'Stopping…':'Stop';
    $('log').textContent=(s.log||[]).join('\\n');
    const w=await (await fetch('/api/swings')).json();
    const key=JSON.stringify(w.map(x=>[x.id,x.status]));
    if(key!==last){last=key;
      $('count').textContent=w.length?`${w.length} saved`:'';
      $('swings').innerHTML=w.map(x=>{const h=`/swing/${encodeURIComponent(x.id)}`;
        return `<tr><td><a href="${h}">${esc(x.created||x.id)}<br><span class="muted small">${esc(x.source||'')}</span></a></td>
        <td class=num><a href="${h}" tabindex=-1>${deg(x.attack_angle_deg)}</a></td>
        <td class=num><a href="${h}" tabindex=-1>${deg(x.vertical_bat_angle_deg)}</a></td>
        <td class="num hide"><a href="${h}" tabindex=-1>${mph(x.bat_speed_mph)}</a></td>
        <td class=hide><a href="${h}" tabindex=-1>${tag(x.status)}</a></td></tr>`}).join('')
        ||'<tr><td colspan=5 class=empty>No swings yet. Start a capture, or press Simulate swing to test without hardware.</td></tr>';
    }
  }catch(e){const el=$('state');el.dataset.s='offline';el.querySelector('span').textContent='Offline';
    $('msg').textContent='The app is not reachable. Check that run_app.py is running on the Jetson.'}
}
tick();setInterval(tick,1500);
</script></body></html>"""


def _deg(v):
    return None if v is None else ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.1f}"


def swing_page(d: dict) -> str:
    sid = html.escape(d["id"])
    meta = d.get("meta", {})
    sj = d.get("swing", {})
    m = sj.get("metrics", {})
    diag = sj.get("diagnostics", {})
    files = d.get("files", [])
    contact = m.get("contact_detected", True)
    reliable = m.get("speed_reliable", True)
    speed = m.get("bat_speed_mph") if contact else m.get("peak_bat_speed_mph")

    def cell(label, value, unit, ref, ok=None):
        u = '<small class=dg>°</small>' if unit == "°" else f'<small>{unit}</small>'
        v = '<dd class=na>–</dd>' if value is None else f'<dd>{value}{u}</dd>'
        cls = " in" if ok else ""
        return f'<div><dt>{label}</dt>{v}<div class="ref{cls}">{ref}</div></div>'

    aoa, vba = m.get("attack_angle_deg"), m.get("vertical_bat_angle_deg")
    ttc = m.get("time_to_contact_s")
    readout = (
        cell("Attack angle", _deg(aoa), "°", "Blast target +6° to +14°",
             aoa is not None and 6 <= aoa <= 14)
        + cell("Vertical bat angle", _deg(vba), "°", "Blast college −23° to −33°",
               vba is not None and -33 <= vba <= -23)
        + cell("Bat speed at impact" if contact else "Peak barrel speed",
               None if speed is None else f"{speed:.1f}", "mph",
               "Sweet spot at contact" if contact else "Dry swing: no impact measured")
        + cell("Time to contact" if contact else "Swing time",
               None if ttc is None else f"{ttc * 1e3:.0f}", "ms", "From swing start"))
    cam = ""
    if m.get("attack_angle_cam_deg") is not None or m.get("vertical_bat_angle_cam_deg") is not None:
        a, b = _deg(m.get("attack_angle_cam_deg")), _deg(m.get("vertical_bat_angle_cam_deg"))
        cam = f"Camera-only check: attack {a or '–'}°, vertical {b or '–'}°."

    replay = ""
    if "replay.json" in files:
        replay = f"""<section class=stage id=replay data-url="/files/{sid}/replay.json" aria-label="3D swing replay">
  <canvas class=view aria-label="3D swing replay: drag to rotate, scroll to zoom"></canvas>
  <div class=transport>
    <button class="btn primary play" aria-label="Play"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 4.5v11l9-5.5z" fill="currentColor"/></svg><span>Play</span></button>
    <span class=time aria-live=off>0.000 s</span>
    <input type=range min=0 max=1000 value=0 step=1 aria-label="Replay time">
    <select class=rate aria-label="Playback speed"><option value="0.1">1/10 speed</option><option value="0.25" selected>1/4 speed</option>
      <option value="1">Real time</option></select>
    <select class=replay-view aria-label="Camera view"><option value="iso">3D</option><option value="xy">XY (top)</option>
      <option value="xz">XZ (front)</option><option value="yz">YZ (side)</option></select>
  </div>
  <div class=legend><span><i></i>Camera-tracked path</span><span><i class=est></i>IMU/model estimate between camera frames</span>
    <span><i class=ghost></i>Full swing path</span></div>
  <canvas class=speedplot aria-label="Camera-supported barrel speed over time"></canvas>
  <pre class=replay-coordinates></pre>
  <p class=replay-status>Loading replay…</p>
</section>
<p class="note small">Drag to rotate, scroll to zoom. Coordinates in metres from the knob at swing start:
X camera-right, Y forward, Z up. The bat is drawn only where a camera pose is within
{html.escape(str(int(1000 * 0.25)))} ms; estimated motion is never used for speed.</p>
<script src="/replay.js" defer></script>"""

    img = (f'<a href="/files/{sid}/swing.png" target=_blank><img src="/files/{sid}/swing.png" '
           f'alt="Swing report image: speed, attack angle, vertical bat angle, bat path"></a>'
           if "swing.png" in files else '<p class=muted>No report image (processing failed; see the log).</p>')

    quality = meta.get("camera_quality", {}) or {}
    rp = diag.get("replay") or {}
    qc = m.get("quality_checks") or {}
    facts = []

    def fact(k, v):
        facts.append(f"<div><dt>{k}</dt><dd>{html.escape(str(v))}</dd></div>")
    if "camera_coverage" in diag:
        fact("Camera coverage in swing", f"{100 * diag['camera_coverage']:.0f}%")
    if rp.get("active_swing_estimated_fraction") is not None:
        fact("IMU-filled replay in swing", f"{100 * rp['active_swing_estimated_fraction']:.0f}%")
    if rp.get("active_swing_hidden_fraction"):
        fact("Hidden (too far from camera)", f"{100 * rp['active_swing_hidden_fraction']:.0f}%")
    if "time_offset_ms" in diag:
        fact("Camera ↔ IMU time offset", f"{diag['time_offset_ms']:+.1f} ms")
    if "sync_correlation" in diag:
        fact("Timing match", f"{diag['sync_correlation']:.2f} (≥ 0.5 good)")
    if "calib_rms_axis_deg" in diag:
        fact("IMU vs camera bat axis", f"{diag['calib_rms_axis_deg']:.1f}° (≤ 5° good)")
    if qc.get("marker_residual_mm") is not None:
        fact("Band residual", f"{qc['marker_residual_mm']:.0f} mm (≤ 30 mm good)")
    if "imu_gaps_over_10ms" in diag:
        fact("IMU gaps > 10 ms", diag["imu_gaps_over_10ms"])
    if quality:
        fps = quality.get("effective_saved_fps")
        fact("Saved video", f"{quality.get('saved_frames')} frames · "
             f"{'n/a' if fps is None else f'{fps:.1f}'} FPS")
    window = meta.get("capture_window") or {}
    if window:
        fact("Trigger window", f"{window['pre_s']:g} s before + {window['post_s']:g} s after")
    note = m.get("speed_note") or ""
    warn = "" if reliable else " warn"
    interrupted = ("<p class='note warn'>Stop interrupted this window; the post-roll is incomplete.</p>"
                   if window.get("interrupted_post_roll") else "")
    filelinks = "".join(f'<a href="/files/{sid}/{html.escape(n)}">{html.escape(n)}</a>' for n in files)
    status = html.escape(str(meta.get("status", "")))
    return _head(f"Swing {sid} · AI Baseball Training") + f"""
<main class=wrap>
<a class=crumb href="/">{ARROW}All swings</a>
<h1>Swing {html.escape(meta.get('created', '') or d['id'])}</h1>
<p class=meta>{html.escape(meta.get('source', ''))} · {status} · code {html.escape(str(meta.get('git', '')))}</p>
<dl class=readout>{readout}</dl>
{replay}
<div class=cols>
  <section class=panel><h2>Tracking quality</h2><dl class=facts>{''.join(facts) or '<p class=muted>No diagnostics.</p>'}</dl>
    <p class="note{warn}">{html.escape(note)}</p><p class=note>{html.escape(cam)}</p>{interrupted}</section>
  <section class="panel report"><h2>Report image</h2>{img}</section>
</div>
<section class=panel><h2>Files</h2><div class=files>{filelinks}</div>
  <div class=actions><button class="btn danger" onclick="if(confirm('Delete this swing and its files?'))fetch('/api/delete/{sid}',{{method:'POST'}}).then(()=>location='/')">Delete swing</button></div></section>
</main></body></html>"""


def make_handler(backend: Backend, restart):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):          # keep the terminal quiet
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj))

        def do_GET(self):
            p = unquote(self.path.split("?")[0])
            if p == "/":
                return self._send(200, INDEX, "text/html; charset=utf-8")
            if p == "/replay.js":
                with open(os.path.join(os.path.dirname(__file__), 'replay.js')) as f:
                    return self._send(200, f.read(), 'text/javascript; charset=utf-8')
            if p.startswith("/static/"):
                root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
                path = os.path.normpath(os.path.join(root, p[len("/static/"):]))
                if path.startswith(root + os.sep) and os.path.isfile(path):
                    with open(path, "rb") as f:
                        return self._send(200, f.read(), STATIC_TYPES.get(
                            os.path.splitext(path)[1].lower(), "application/octet-stream"))
                return self._send(404, "Not found", "text/plain")
            if p == "/api/status":
                return self._json({**backend.status(), "git": git_info()})
            if p == "/api/swings":
                return self._json(backend.list_swings())
            if p.startswith("/swing/"):
                d = backend.swing_detail(p.split("/", 2)[2])
                if d is None:
                    return self._send(404, "Not found", "text/plain")
                return self._send(200, swing_page(d), "text/html; charset=utf-8")
            if p.startswith("/files/"):
                parts = p.split("/")
                if len(parts) == 4:
                    sid, name = os.path.basename(parts[2]), os.path.basename(parts[3])
                    path = os.path.join(SWINGS, sid, name)
                    if os.path.isfile(path):
                        with open(path, "rb") as f:
                            return self._send(200, f.read(),
                                              TYPES.get(os.path.splitext(name)[1].lower(), "application/octet-stream"))
                return self._send(404, "Not found", "text/plain")
            return self._send(404, "Not found", "text/plain")

        def do_POST(self):
            p = unquote(self.path.split("?")[0])
            if p == "/api/start":
                try:
                    size = int(self.headers.get('Content-Length', 0))
                    if not 0 <= size <= 4096:
                        raise ValueError('Invalid request size')
                    options = json.loads(self.rfile.read(size) or b'{}')
                    ok = backend.start_hardware(options.get('capture_mode', '120fps'),
                                                options.get('seconds', 5),
                                                options.get('capture_kind', 'triggered'))
                except (ValueError, TypeError, AttributeError) as e:
                    return self._json({'ok': False, 'message': str(e)}, 400)
                return self._json({"ok": ok, "message": backend.message})
            if p == "/api/stop":
                threading.Thread(target=backend.stop, daemon=True).start()
                return self._json({"ok": True, "message": "Stopping..."})
            if p == "/api/demo":
                if backend.mode != "idle" or backend.busy:
                    return self._json({"ok": False, "message": "Busy -- stop recording first."})
                threading.Thread(target=backend.demo_swing, daemon=True).start()
                return self._json({"ok": True, "message": "Simulating a swing..."})
            if p == "/api/update":
                if backend.mode != "idle" or backend.busy:
                    return self._json({"ok": False, "message": "Stop recording before updating."})
                out = git_pull()
                backend.say("git pull: " + out.splitlines()[-1] if out else "git pull done")
                self._json({"ok": True, "output": out + "\n\nRestarting the app..."})
                threading.Thread(target=restart, daemon=True).start()
                return
            if p.startswith("/api/delete/"):
                return self._json({"ok": backend.delete_swing(p.rsplit("/", 1)[1])})
            return self._send(404, "Not found", "text/plain")

    return H


def relaunch():
    """Start this app again with the same arguments (after git pull). Linux, Mac and Windows."""
    os.environ["DCKFT_APP_PULLED"] = "1"
    if os.name == "nt":               # os.execv on Windows detaches from the terminal: run a child instead
        import subprocess
        sys.exit(subprocess.call([sys.executable] + sys.argv))
    os.execv(sys.executable, [sys.executable] + sys.argv)


def _bind(host, port, handler):
    for _ in range(20):               # the previous instance may still be releasing the port
        try:
            return ThreadingHTTPServer((host, port), handler)
        except OSError:
            time.sleep(0.5)
    return ThreadingHTTPServer((host, port), handler)


def serve(backend: Backend, host="0.0.0.0", port=8000, restart=None):
    box = {"restart": False}

    def request_restart():            # Update button: stop serving, then relaunch from the main thread
        time.sleep(1.0)
        box["restart"] = True
        box["httpd"].shutdown()

    httpd = _bind(host, port, make_handler(backend, restart or request_restart))
    box["httpd"] = httpd
    print(f"AI Baseball Training app on http://{host}:{port}  (Ctrl+C to quit)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        backend.stop(wait=True)
        httpd.server_close()
    if box["restart"]:
        print("Restarting with the updated code ...")
        relaunch()

