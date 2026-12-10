"""
server.py -- a small web app for recording and reviewing swings (Python standard library only).

    python3 run_app.py                 # then open http://<orin-ip>:8000 from any browser

Pages: /  (record / simulate / update, swing list)   /swing/<id>  (render + angles + downloads)
API:   GET /api/status  /api/swings  /api/export?ids=a,b   POST /api/start  /api/stop  /api/demo
       POST /api/update  /api/delete/<id>  /api/delete_many     GET /files/<id>/<name>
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
from .imu_demo import demo as imu_demo

# Fixed content types: on Windows, mimetypes reads the registry, which can report wrong types
TYPES = {".png": "image/png", ".mp4": "video/mp4", ".webm": "video/webm", ".json": "application/json",
         ".csv": "text/csv; charset=utf-8", ".jsonl": "text/plain; charset=utf-8",
         ".txt": "text/plain; charset=utf-8", ".log": "text/plain; charset=utf-8"}
STATIC_TYPES = {".css": "text/css; charset=utf-8", ".woff2": "font/woff2", ".txt": "text/plain; charset=utf-8"}

ICON = ('<svg width="30" height="30" viewBox="0 0 30 30" aria-hidden="true">'
        '<rect width="30" height="30" rx="8" fill="var(--navy)"/>'
        '<circle cx="15" cy="15" r="8.6" fill="none" stroke="#fff" stroke-width="1.8"/>'
        '<path d="M10.6 8.4c1.9 1.8 2.9 4 2.9 6.6s-1 4.8-2.9 6.6M19.4 8.4c-1.9 1.8-2.9 4-2.9 6.6s1 4.8 2.9 6.6" '
        'fill="none" stroke="var(--vu-blue)" stroke-width="1.6" stroke-linecap="round" stroke-dasharray="1.8 2"/></svg>')
ARROW = ('<svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true"><path d="M12.5 4.5 7 10l5.5 5.5" '
         'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>')
CHEV = ('<svg class=chev viewBox="0 0 20 20" width="16" height="16" aria-hidden="true"><path d="m7.5 4.5 5.5 5.5-5.5 5.5" '
        'fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>')


def _head(title, tab=None):
    """Frosted top bar: brand, then a segmented Capture | Swings switch (tabs on the home page)."""
    def seg(name, label):
        on = ' aria-selected="true"' if tab == name or (tab == "swing" and name == "swings") else ' aria-selected="false"'
        if tab is None or tab == "swing":
            return f'<a class=seg href="/#{name}" role=tab{on}>{label}</a>'
        return f'<button class=seg role=tab data-tab="{name}"{on}>{label}</button>'
    return ('<!doctype html><html lang=en><head><meta charset=utf-8>'
            '<meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover">'
            '<meta name=theme-color content="#f2f4f8">'
            f'<title>{title}</title><link rel=stylesheet href="/static/app.css"></head><body>'
            '<header class=bar><div class=wrap><a class=brand href="/" aria-label="AI Baseball Training home">' + ICON +
            '<span>AI Baseball Training</span></a>'
            '<nav class=segmented role=tablist aria-label="Sections">' + seg("capture", "Capture")
            + seg("swings", 'Swings <span class=badge id=count></span>') + '</nav>'
            '<span class=code id=git></span></div></header>')


INDEX = _head("AI Baseball Training", "capture") + """
<main class=wrap>
<section id=tab-capture class=tab role=tabpanel aria-label="Capture">
  <h1>Capture</h1>
  <div class="card hero">
    <div class=state id=state data-s=idle role=status aria-live=polite><i></i><span>Ready</span></div>
    <p class=message id=msg>Connecting to the Jetson…</p>
    <div class=actions>
      <button class="btn primary big" id=start onclick="post('/api/start')">Start continuous capture</button>
      <button class="btn big" id=stop onclick="post('/api/stop')" disabled>Stop</button>
    </div>
    <p class=chip id=imusum><span class=dot></span>IMU not running</p>
  </div>

  <a class="card last" id=last href="/#swings" hidden></a>

  <div class=group>
    <details class=row-group>
      <summary><span class=label>Settings</span><span class=value id=setsum>Continuous · 120 FPS</span>""" + CHEV + """</summary>
      <div class=body>
        <label class=field>Capture
          <select id=captureKind onchange="tick()">
            <option value="triggered">Continuous: IMU trigger, 1.5 s before + 0.75 s after</option>
            <option value="clip">Manual test clip</option></select></label>
        <label class=field>Camera
          <select id=captureMode onchange="tick()">
            <option value="120fps">High FPS · 960×600 · 120 FPS</option>
            <option value="1080p60">High quality · 1920×1080 · 60 FPS</option></select></label>
        <label class=field>Test clip length
          <select id=captureSeconds><option value="5">5 seconds</option><option value="10">10 seconds</option></select></label>
      </div>
    </details>
  </div>
  <details class=diag>
    <summary><span class=show>Show diagnostics</span><span class=hide>Hide diagnostics</span></summary>
  <div class=group>
    <details class=row-group open>
      <summary><span class=label>Sensors</span><span class=value></span>""" + CHEV + """</summary>
      <dl class="body list">
        <div><dt>IMU</dt><dd id=imu>Not running</dd></div>
        <div><dt>IMU gaps over 10 ms</dt><dd id=imugaps>–</dd></div>
        <div><dt>Camera frames</dt><dd id=camframes>–</dd></div>
        <div><dt>Trigger buffer</dt><dd id=ring>–</dd></div>
        <p class=foot id=trigger></p>
      </dl>
    </details>
    <details class=row-group>
      <summary><span class=label>Activity log</span><span class=value></span>""" + CHEV + """</summary>
      <pre class=body id=log></pre>
    </details>
    <details class=row-group>
      <summary><span class=label>Software</span><span class=value id=gitsum></span>""" + CHEV + """</summary>
      <div class=body><p class=foot>The Update button in the bottom-right corner pulls the latest code from GitHub
        and restarts the app (stop capture first).</p></div>
    </details>
  </div>
  </details>
</section>

<section id=tab-swings class=tab role=tabpanel aria-label="Swings" hidden>
  <div class=title-row><h1>Swings</h1><span class=spacer></span>
    <button class="btn plain sel" id=selToggle onclick="toggleSelect()">Select</button>
    <button class="btn tinted" id=demo onclick="post('/api/demo')"><svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="7" fill="none" stroke="currentColor" stroke-width="1.7"/><path d="M7 4.6c1.3 1.5 2 3.3 2 5.4s-.7 3.9-2 5.4M13 4.6c-1.3 1.5-2 3.3-2 5.4s.7 3.9 2 5.4" fill="none" stroke="currentColor" stroke-width="1.4" stroke-dasharray="1.6 1.8"/></svg>Simulate swing</button></div>
  <div class="group swings" id=swings><p class=empty>Loading swings…</p></div>
</section>
</main>
<a class="corner left" href="/imu" title="Record the wrist IMU and compare raw vs Kalman-filtered">
  <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 10h3l2-5 3 10 2-6 1.5 3H18"/></svg>Demonstrate IMU</a>
<button class=corner id=update onclick="update()" title="Pull the latest code from GitHub and restart">
  <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><path d="M16 10a6 6 0 1 1-1.8-4.3M16 3.5v3.4h-3.4"/></svg>Update</button>
<div class=selbar id=selbar hidden>
  <span id=selcount>0 selected</span>
  <button class="btn plain" onclick="selAll()">Select all</button>
  <button class="btn tinted" id=exportSel onclick="exportSel()" disabled>Export</button>
  <button class="btn danger" id=deleteSel onclick="deleteSel()" disabled>Delete</button>
</div>
<script>
const $=id=>document.getElementById(id);
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const deg=v=>v==null?'–':(v>0?'+':v<0?'−':'')+Math.abs(v).toFixed(1)+'°';
const mph=v=>v==null?'–':v.toFixed(1);
const CHEV='""" + CHEV.replace("'", "\\'") + """';
let last='', prevState='', selecting=false;
const picked=new Set();
function toggleSelect(on){
  selecting=on===undefined?!selecting:on; picked.clear();
  document.body.classList.toggle('selecting',selecting);
  $('selToggle').textContent=selecting?'Done':'Select'; $('selbar').hidden=!selecting; last=''; tick(); refreshSel();
}
function refreshSel(){
  $('selcount').textContent=picked.size+' selected';
  $('exportSel').disabled=$('deleteSel').disabled=!picked.size;
  document.querySelectorAll('.srow').forEach(r=>r.classList.toggle('picked',picked.has(r.dataset.id)));
}
function rowClick(e,id){ if(!selecting)return; e.preventDefault(); picked.has(id)?picked.delete(id):picked.add(id); refreshSel(); }
function selAll(){ document.querySelectorAll('.srow').forEach(r=>picked.add(r.dataset.id)); refreshSel(); }
function exportSel(){ if(picked.size)location.href='/api/export?ids='+encodeURIComponent([...picked].join(',')); }
async function deleteSel(){
  if(!picked.size||!confirm(`Delete ${picked.size} swing${picked.size>1?'s':''} and their files? This cannot be undone.`))return;
  await fetch('/api/delete_many',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ids:[...picked]})});
  toggleSelect(false);
}
const BALL='<svg viewBox="0 0 22 22"><circle cx="11" cy="11" r="10" fill="#fff" stroke="#c9d1df"/><path d="M6.5 3.5c1.6 2 2.4 4.5 2.4 7.5s-.8 5.5-2.4 7.5M15.5 3.5c-1.6 2-2.4 4.5-2.4 7.5s.8 5.5 2.4 7.5" fill="none" stroke="#e0313a" stroke-width="1.3" stroke-dasharray="1.6 1.6"/></svg>';
function throwBall(){
  const hero=document.querySelector('.hero');if(!hero||matchMedia('(prefers-reduced-motion: reduce)').matches)return;
  const b=document.createElement('span');b.className='fly';b.innerHTML=BALL;b.style.setProperty('--w',hero.clientWidth+'px');
  hero.appendChild(b);b.addEventListener('animationend',e=>{if(e.animationName==='fly-x')b.remove();});
}
function show(name){
  name=name==='swings'?'swings':'capture';
  for(const t of ['capture','swings']){$('tab-'+t).hidden=t!==name;}
  document.querySelectorAll('.seg').forEach(b=>b.setAttribute('aria-selected',String(b.dataset.tab===name)));
  if(location.hash!=='#'+name)history.replaceState(null,'','#'+name);
}
document.querySelectorAll('.seg').forEach(b=>b.addEventListener('click',()=>show(b.dataset.tab)));
addEventListener('hashchange',()=>show(location.hash.slice(1)));
show(location.hash.slice(1));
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
  if(r.startsWith('armed'))return['armed','Armed. Swing.'];
  return['live','Warming up'];
}
function tag(st,good){
  st=st||'';if(good!=null&&(st==='ok'||st.startsWith('saved')))st=good?'ok':'saved';  // camera coverage rule
  const c=st==='ok'?'ok':/fail|error/i.test(st)?'bad':st?'warn':'';
  const t=st==='ok'?'Good tracking':st.startsWith('saved')?'Review tracking':st;return `<span class="tag ${c}">${esc(t)}</span>`;
}
function metrics(x,speed=x.bat_speed_mph){
  return `<span class=m><b>${deg(x.attack_angle_deg)}</b><small>Attack</small></span>
    <span class=m><b>${deg(x.vertical_bat_angle_deg)}</b><small>Bat angle</small></span>
    <span class=m><b>${mph(speed)}</b><small>mph</small></span>`;
}
async function tick(){
  try{
    const s=await (await fetch('/api/status')).json();
    const [k,label]=stateOf(s);const el=$('state');
    if(k!==prevState){el.classList.remove('flip');void el.offsetWidth;el.classList.add('flip');
      if(k==='triggered')throwBall();prevState=k;}
    el.dataset.s=k;el.querySelector('span').textContent=label;
    document.body.classList.toggle('live',s.mode==='hardware');
    $('msg').textContent=s.message||'';
    if(s.git&&s.git.commit){$('git').textContent=s.git.commit;$('gitsum').textContent=`${s.git.commit} · ${s.git.date}`;$('git').title=s.git.subject||'';}
    const imu=s.imu;
    $('imusum').innerHTML=imu?`<span class="dot ${imu.state}"></span>${esc(imu.text)}`:'<span class=dot></span>IMU not running · starts with capture';
    $('imu').textContent=imu?imu.text:'Not running';if(imu&&imu.parser)$('imu').title=imu.parser;
    $('imugaps').textContent=imu?`${imu.gaps_over_10ms}${imu.largest_gap_ms?` · longest ${imu.largest_gap_ms.toFixed(0)} ms`:''}${imu.clock_restarts?` · ${imu.clock_restarts} restart(s)`:''}`:'–';
    $('camframes').textContent=s.frames&&s.frames.camera?s.frames.camera.toLocaleString():'–';
    $('ring').textContent=s.ring||'–';
    $('trigger').textContent=s.trigger?'Trigger: '+s.trigger:'';
    const kind=$('captureKind').value, idle=s.mode==='idle'&&!s.busy;
    const stopping=s.mode==='hardware'&&/^stopping/i.test(s.message||'');
    $('setsum').textContent=(kind==='triggered'?'Continuous':'Test clip')+' · '+($('captureMode').value==='120fps'?'120 FPS':'1080p 60 FPS');
    // Look elements up by id: a bare `stop` is the browser's window.stop(), not the button.
    $('captureMode').disabled=$('captureKind').disabled=!idle;$('captureSeconds').disabled=!idle||kind!=='clip';
    $('start').textContent=kind==='triggered'?'Start continuous capture':'Record test clip';
    $('start').disabled=!idle;$('demo').disabled=!idle;$('update').disabled=!idle;
    $('stop').disabled=s.mode!=='hardware'||stopping;$('stop').textContent=stopping?'Stopping…':'Stop';
    $('log').textContent=(s.log||[]).join('\\n');
    const w=await (await fetch('/api/swings')).json();
    const key=JSON.stringify(w.map(x=>[x.id,x.status]))+selecting;
    if(key!==last){last=key;
      $('count').textContent=w.length||'';
      const l=$('last');
      if(w.length){const x=w[0];l.hidden=false;l.href='/swing/'+encodeURIComponent(x.id);
        l.innerHTML=`<span class=lt><span class=label>Last swing</span><span class=sub>${esc(x.created||x.id)}</span></span>${metrics(x)}${CHEV}`;}
      else l.hidden=true;
      $('swings').innerHTML=w.map(x=>`<a class=srow data-id="${esc(x.id)}" href="/swing/${encodeURIComponent(x.id)}" onclick="rowClick(event,this.dataset.id)"><span class=check aria-hidden=true></span>
        <span class=lt><span class=label>${esc(x.created||x.id)}</span><span class=sub>${esc(x.source||'')} ${tag(x.status,x.tracking_good)}</span></span>
        ${metrics(x,x.bat_speed_ungated_mph)}${CHEV}</a>`).join('')
        ||'<p class=empty>No swings yet. Start a capture, or press Simulate swing to test without hardware.</p>';
      refreshSel();
    }
  }catch(e){const el=$('state');el.dataset.s='offline';el.querySelector('span').textContent='Offline';
    $('msg').textContent='The app is not reachable. Check that run_app.py is running on the Jetson.'}
}
tick();setInterval(tick,1500);
</script></body></html>"""


def _deg(v):
    return None if v is None else ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.1f}"


IMU_PAGE = _head("Demonstrate IMU · AI Baseball Training") + """
<style>
.imu-sub{color:var(--ink-2);margin:-8px 0 20px;font-size:15px}
.imu-stats{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:18px 0 4px}
.imu-stats div{background:var(--fill);border-radius:12px;padding:10px 8px}
.imu-stats b{display:block;font:700 22px/1.1 var(--font);color:var(--navy);letter-spacing:-.02em}
.imu-stats span{font-size:13px;color:var(--ink-3)}
.imu-msg{min-height:1.4em;margin:12px 0 0;font-size:15px;color:var(--ink-2)}
.imu-msg.err{color:var(--red)}
.imu-live{background:var(--stage);border-radius:14px;margin-top:16px;padding:10px}
.imu-live canvas{width:100%;height:120px;display:block}
.imu-chart{padding:16px 18px 12px}
.imu-chart h2{font:600 17px/1.2 var(--font);margin:0 0 2px;color:var(--ink)}
.imu-chart p{margin:0 0 10px;font-size:13px;color:var(--ink-3)}
.imu-chart canvas{width:100%;height:220px;display:block}
.imu-tune{display:flex;align-items:center;gap:12px;padding:12px 18px;border-top:.5px solid var(--sep);font-size:15px;color:var(--ink-2)}
.imu-tune input{flex:1;accent-color:var(--navy)}
.imu-dl{width:100%}
</style>
<main class=wrap>
<a class=crumb href="/">""" + ARROW + """Back</a>
<h1>Demonstrate IMU</h1>
<p class=imu-sub>Record the wrist sensor, then compare the raw gyro signal with the Kalman-filtered one. Nothing is saved.</p>
<section class="card hero">
  <div class=state id=state data-s=idle><i></i><span id=stateTxt>Ready</span></div>
  <div class=imu-stats><div><b id=el>0.0 s</b><span>Recorded</span></div><div><b id=ns>0</b><span>Samples</span></div><div><b id=hz>–</b><span>Rate</span></div></div>
  <div class=imu-live id=live hidden><canvas id=livec></canvas></div>
  <p class=imu-msg id=msg>Press Start, move or shake the wrist sensor, then press Stop.</p>
  <div class=actions><button class="btn primary big" id=start>Start recording</button><button class="btn big" id=stop disabled>Stop</button></div>
</section>
<div id=results hidden>
<div class=group><div class=imu-chart><h2>Unfiltered</h2><p>Raw gyro magnitude |ω| straight from the sensor</p><canvas id=c1></canvas></div></div>
<div class=group><div class=imu-chart><h2>Kalman filtered</h2><p>Filtered |ω| in navy, raw signal faint underneath</p><canvas id=c2></canvas></div>
<div class=imu-tune><span>Less</span><input type=range min=0 max=100 value=50 id=smooth aria-label="Smoothing"><span>More smoothing</span></div></div>
<button class="btn tinted big imu-dl" id=dl><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 3v10m-4-4 4 4 4-4M4 16h12" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>Download graphs</button>
</div>
</main>
<script>
// Element lookups by id: a bare `stop` would be the browser's window.stop().
const $=id=>document.getElementById(id);
let T=[],W=[],timer=null,recording=false;
const R=400;                                   // measurement noise, (deg/s)^2
const qOf=v=>8000*Math.pow(10,(50-v)/25);      // process noise, (deg/s)^2/s; slider right = smaller q = smoother
function kalman(q){let x=W[0],p=R;const o=new Array(W.length);
  for(let k=0;k<W.length;k++){if(k)p+=q*Math.max(T[k]-T[k-1],0);const g=p/(p+R);x+=g*(W[k]-x);p*=1-g;o[k]=x;}return o}
function niceStep(v){if(!(v>0))return 20;const e=Math.pow(10,Math.floor(Math.log10(v))),m=v/e;for(const k of [1,2,2.5,5,10])if(m<=k)return k*e;return 10*e}
function plot(c,series,opt={}){
  const d=window.devicePixelRatio||1,Wd=c.clientWidth||600,H=c.clientHeight||220;c.width=Wd*d;c.height=H*d;
  const g=c.getContext('2d');g.scale(d,d);if(opt.bg){g.fillStyle=opt.bg;g.fillRect(0,0,Wd,H)}
  const dark=!!opt.dark,L=dark?6:48,B=dark?6:26,Tp=dark?6:(opt.title?36:24),Rt=10,pw=Wd-L-Rt,ph=H-Tp-B;
  const s0=series[0];if(!s0.t.length)return;
  const t0=s0.t[0],t1=Math.max(s0.t[s0.t.length-1],t0+1e-3);
  let ym=0;for(const s of series)for(const v of s.y)if(v>ym)ym=v;const st=niceStep(ym*1.05/4);ym=Math.max(st,Math.ceil(ym*1.05/st)*st);
  const X=t=>L+pw*(t-t0)/(t1-t0),Y=v=>Tp+ph-ph*Math.min(v,ym)/ym;
  g.font='12px -apple-system,BlinkMacSystemFont,Helvetica,sans-serif';
  if(!dark){g.strokeStyle='#e6e9f0';g.fillStyle='#7a849b';g.lineWidth=1;
    for(let v=0;v<=ym+1e-9;v+=st){const py=Y(v);g.beginPath();g.moveTo(L,py);g.lineTo(L+pw,py);g.stroke();g.fillText(Math.round(v),4,py+4)}
    g.fillText('deg/s',4,Tp-12);
    const span=t1-t0,step=span>60?10:span>24?5:span>10?2:span>4?1:.5;
    for(let s=Math.ceil(t0/step)*step;s<=t1+1e-9;s+=step){const px=X(s),lab=(Math.round(s*10)/10)+' s';g.fillText(lab,Math.min(Math.max(px-8,L-6),Wd-g.measureText(lab).width-2),H-6)}}
  for(const s of series){g.strokeStyle=s.c;g.globalAlpha=s.a||1;g.lineWidth=s.lw||1;g.lineJoin='round';g.beginPath();
    const n=s.t.length,stepI=Math.max(1,Math.floor(n/(pw*2)));
    for(let i=0;i<n;i+=stepI){const px=X(s.t[i]),py=Y(s.y[i]);i?g.lineTo(px,py):g.moveTo(px,py)}g.stroke();g.globalAlpha=1}
  if(opt.title){g.fillStyle='#0b1630';g.font='600 14px -apple-system,Helvetica,sans-serif';g.fillText(opt.title,L,16)}
}
function setState(k,txt){const s=$('state');s.dataset.s=k;$('stateTxt').textContent=txt}
function msg(t,err){const m=$('msg');m.textContent=t||'';m.classList.toggle('err',!!err)}
function stats(j){$('el').textContent=(j.elapsed||0).toFixed(1)+' s';$('ns').textContent=(j.n||0).toLocaleString();$('hz').textContent=j.rate?Math.round(j.rate)+' Hz':'–'}
function drawLive(){if(!T.length)return;let i=T.length-1;const tEnd=T[i];while(i>0&&T[i-1]>tEnd-3)i--;
  plot($('livec'),[{t:T.slice(i),y:W.slice(i),c:'#f2378e',lw:1.2}],{dark:true})}
function drawResults(){if(T.length<2)return;$('results').hidden=false;
  const q=qOf(+$('smooth').value);
  plot($('c1'),[{t:T,y:W,c:'#f2378e',lw:1}]);
  plot($('c2'),[{t:T,y:W,c:'#f2378e',a:.22,lw:1},{t:T,y:kalman(q),c:'#00205b',lw:2}])}
async function poll(){
  let j;try{j=await (await fetch('/api/imu/data?since='+T.length)).json()}catch(e){msg('Could not reach the Jetson. Is run_app.py still running?',true);return}
  if(j.since===T.length){T.push(...j.t);W.push(...j.w)}
  stats(j);if(recording)drawLive();
  if(!j.running){clearInterval(timer);timer=null;finish(j)}
}
function finish(j){
  recording=false;$('live').hidden=true;$('start').disabled=false;$('stop').disabled=true;$('stop').textContent='Stop';
  $('start').textContent='Record again';
  if(T.length>1){setState('idle','Recorded');msg(j.error?j.error:'Drag the slider to change how much the Kalman filter smooths.',!!j.error);drawResults()}
  else{setState('idle','Ready');msg(j.error||'No IMU samples arrived. Is the wrist sensor on?',true)}
}
function beginPolling(){recording=true;setState('live','Recording');$('live').hidden=false;$('results').hidden=true;
  $('start').disabled=true;$('stop').disabled=false;msg('Move or shake the wrist sensor, then press Stop.');
  if(!timer)timer=setInterval(poll,250)}
$('start').onclick=async()=>{
  $('start').disabled=true;T=[];W=[];
  let j;try{j=await (await fetch('/api/imu/start',{method:'POST'})).json()}catch(e){j={ok:false,message:'Could not reach the Jetson.'}}
  if(!j.ok){$('start').disabled=false;msg(j.message,true);return}
  beginPolling()};
$('stop').onclick=async()=>{$('stop').disabled=true;$('stop').textContent='Stopping…';
  try{await fetch('/api/imu/stop',{method:'POST'})}catch(e){}poll()};
$('smooth').oninput=drawResults;
addEventListener('resize',()=>{if(!$('results').hidden)drawResults()});
$('dl').onclick=()=>{
  const q=qOf(+$('smooth').value),c=document.createElement('canvas');c.style.cssText='position:fixed;left:-9999px;width:1200px;height:420px';document.body.appendChild(c);
  const save=(name,series,title)=>{plot(c,series,{bg:'#fff',title});const a=document.createElement('a');a.download=name;a.href=c.toDataURL('image/png');a.click()};
  save('imu_unfiltered.png',[{t:T,y:W,c:'#f2378e',lw:1}],'Unfiltered gyro magnitude |ω| (deg/s)');
  setTimeout(()=>{save('imu_kalman_filtered.png',[{t:T,y:W,c:'#f2378e',a:.22,lw:1},{t:T,y:kalman(q),c:'#00205b',lw:2}],'Kalman-filtered |ω| (deg/s), raw underneath');c.remove()},300)};
// Back on the page while a recording is still running (e.g. after a refresh): pick it up again.
fetch('/api/imu/data?since=0').then(r=>r.json()).then(j=>{if(j.running){T=j.t;W=j.w;stats(j);beginPolling()}}).catch(()=>{});
</script></body></html>"""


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
        + cell("Vertical bat angle", _deg(vba), "°", "Blast −23° to −33°",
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
    <select class=rate aria-label="Playback speed"><option value="0.1">1/10 speed</option><option value="0.25">1/4 speed</option><option value="0.5" selected>1/2 speed</option>
      <option value="1">Real time</option></select>
    <select class=replay-view aria-label="Camera view"><option value="iso">3D</option><option value="xy">XY (top)</option>
      <option value="xz">XZ (front)</option><option value="yz">YZ (side)</option></select>
  </div>
  <div class=legend><span><i></i>Camera-tracked path</span><span><i class=est></i>IMU/model estimate between camera frames</span>
    <span><i class=ghost></i>Full swing path (faint)</span></div>
  <canvas class=speedplot aria-label="Camera-supported barrel speed over time"></canvas>
  <pre class=replay-coordinates></pre>
  <p class=replay-status>Loading replay…</p>
</section>
<p class=hint>Drag to rotate, scroll to zoom. Coordinates in metres from the knob at swing start:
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
    good = d.get("tracking_good")             # camera coverage rule; None for swings without coverage
    verdict = (("Good tracking" if good else "Review tracking") if good is not None
               else "Speed withheld" if not reliable else "Good tracking")
    vid = next((n for n in ("swing_video.mp4", "swing_video.webm") if n in files), None)
    view_swing = (f"""<details class=row-group open>
    <summary><span class=label>View swing</span><span class=value>Camera video with tracking</span>{CHEV}</summary>
    <div class="body video"><video src="/files/{sid}/{vid}" controls muted playsinline loop preload=metadata></video>
      <div class=vrate role=group aria-label="Playback speed">
        <button class=on data-r=1>4× slow</button><button data-r=2>2× slow</button><button data-r=4>Real time</button></div>
      <p class=foot>Recorded at 120 FPS and played back 4× slower. Pink circles are the tracked tape bands
        (1 = nearest the knob); the white line is the bat the camera sees.</p></div>
  </details>""" if vid else """<details class=row-group>
    <summary><span class=label>View swing</span><span class=value>No video saved</span>{CHEV}</summary>
    <div class=body><p class=foot>Swings recorded after this update save a tracked video here.</p></div>
  </details>""".replace("{CHEV}", CHEV))
    return _head(f"Swing {sid} · AI Baseball Training", "swing") + f"""
<main class=wrap>
<a class=crumb href="/#swings">{ARROW}Swings</a>
<h1>{html.escape(meta.get('created', '') or d['id'])}</h1>
<p class=meta>{html.escape(meta.get('source', ''))} · <span class="tag {'ok' if verdict == 'Good tracking' else 'warn'}">{verdict}</span></p>
<dl class=readout>{readout}</dl>
{f'<p class="callout warn">{html.escape(note)}</p>' if not reliable and note else ''}
{replay}
<div class=group>
  {view_swing}
  <details class=row-group>
    <summary><span class=label>Other visualizations</span><span class=value>Top view, side view, speed</span>{CHEV}</summary>
    <div class="body viz" id=viz data-url="/files/{sid}/replay.json">
      <p class="foot viz-status">Loading…</p>
      <figure data-chart=top><figcaption>Top view <span>from above, aligned to the swing · navy = bat at contact</span></figcaption><canvas></canvas></figure>
      <figure data-chart=side><figcaption>Side view <span>slope at contact = attack angle · navy = bat</span></figcaption><canvas></canvas></figure>
      <figure class=wide data-chart=speed><figcaption>Barrel speed <span>camera-supported samples</span></figcaption><canvas></canvas></figure>
      <details class=png><summary>Report image (PNG)</summary><div class=report>{img}</div></details>
    </div>
  </details>
</div>
<details class=diag>
  <summary><span class=show>Show diagnostics</span><span class=hide>Hide diagnostics</span></summary>
  <div class=group>
    <details class=row-group open>
      <summary><span class=label>Tracking quality</span><span class=value>{html.escape(f"{100 * diag['camera_coverage']:.0f}% camera coverage" if "camera_coverage" in diag else "")}</span>{CHEV}</summary>
      <div class=body><dl class=list>{''.join(facts) or '<p class=foot>No diagnostics.</p>'}</dl>
        <p class="foot{warn}">{html.escape(note)}</p><p class=foot>{html.escape(cam)}</p>{interrupted}</div>
    </details>
    <details class=row-group>
      <summary><span class=label>Files</span><span class=value>{len(files)} files · code {html.escape(str(meta.get('git', '')))}</span>{CHEV}</summary>
      <div class=body><div class=files>{filelinks}</div></div>
    </details>
  </div>
  <div class=group><button class="btn destructive" onclick="if(confirm('Delete this swing and its files?'))fetch('/api/delete/{sid}',{{method:'POST'}}).then(()=>location='/#swings')">Delete swing</button></div>
</details>
</main>{'<script src="/viz.js" defer></script>' if "replay.json" in files else ''}
<script>document.querySelectorAll('.vrate button').forEach(b=>b.addEventListener('click',()=>{{
  const v=b.closest('.video').querySelector('video');v.playbackRate=Number(b.dataset.r);
  b.parentElement.querySelectorAll('button').forEach(x=>x.classList.toggle('on',x===b));}}));</script></body></html>"""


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

        def _send_range(self, path, ctype, rng):
            size = os.path.getsize(path)
            try:
                a, b = rng[6:].split(",")[0].split("-")
                start = int(a) if a else max(0, size - int(b))
                end = min(size - 1, int(b) if a and b else size - 1)
                if start > end:
                    raise ValueError
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            with open(path, "rb") as f:
                f.seek(start)
                data = f.read(end - start + 1)
            self.send_response(206)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj))

        def _export(self):
            """Zip of the selected swings' results (raw SVO video left out: it can be gigabytes)."""
            import io
            import zipfile
            from urllib.parse import parse_qs, urlparse
            ids = [os.path.basename(i) for i in parse_qs(urlparse(self.path).query).get('ids', [''])[0].split(',') if i]
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
                for sid in ids[:500]:
                    d = os.path.join(SWINGS, sid)
                    if not sid or not os.path.isdir(d):
                        continue
                    for name in sorted(os.listdir(d)):
                        path = os.path.join(d, name)
                        if os.path.isfile(path) and not name.endswith(('.svo', '.svo2')):
                            z.write(path, f"{sid}/{name}")
            data = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="swings_%s.zip"' % time.strftime("%Y%m%d_%H%M"))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            p = unquote(self.path.split("?")[0])
            if p == "/":
                return self._send(200, INDEX, "text/html; charset=utf-8")
            if p == "/viz.js":
                with open(os.path.join(os.path.dirname(__file__), 'viz.js')) as f:
                    return self._send(200, f.read(), 'text/javascript; charset=utf-8')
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
            if p == "/imu":
                return self._send(200, IMU_PAGE, "text/html; charset=utf-8")
            if p == "/api/imu/data":
                from urllib.parse import parse_qs, urlparse
                try:
                    since = int(parse_qs(urlparse(self.path).query).get("since", ["0"])[0])
                except ValueError:
                    since = 0
                return self._json(imu_demo.snapshot(since))
            if p == "/api/status":
                return self._json({**backend.status(), "git": git_info()})
            if p == "/api/swings":
                return self._json(backend.list_swings())
            if p.startswith("/swing/"):
                d = backend.swing_detail(p.split("/", 2)[2])
                if d is None:
                    return self._send(404, "Not found", "text/plain")
                return self._send(200, swing_page(d), "text/html; charset=utf-8")
            if p == "/api/export":
                return self._export()
            if p.startswith("/files/"):
                parts = p.split("/")
                if len(parts) == 4:
                    sid, name = os.path.basename(parts[2]), os.path.basename(parts[3])
                    path = os.path.join(SWINGS, sid, name)
                    if os.path.isfile(path):
                        ctype = TYPES.get(os.path.splitext(name)[1].lower(), "application/octet-stream")
                        rng = self.headers.get("Range", "")
                        if rng.startswith("bytes=") and ctype.startswith("video/"):
                            return self._send_range(path, ctype, rng)    # lets the video seek
                        with open(path, "rb") as f:
                            return self._send(200, f.read(), ctype)
                return self._send(404, "Not found", "text/plain")
            return self._send(404, "Not found", "text/plain")

        def do_POST(self):
            p = unquote(self.path.split("?")[0])
            if p == "/api/imu/start":
                if backend.mode != "idle" or backend.busy:
                    return self._json({"ok": False, "message": "Stop swing capture first (it is using the IMU)."})
                ok, message = imu_demo.start(backend.cfg.imu, backend.imu_port)
                return self._json({"ok": ok, "message": message})
            if p == "/api/imu/stop":
                imu_demo.stop()
                return self._json({"ok": True})
            if p == "/api/start" and imu_demo.running:
                return self._json({"ok": False, "message": "The IMU demo is recording. Stop it first."})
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
                if backend.mode != "idle" or backend.busy or imu_demo.running:
                    return self._json({"ok": False, "message": "Stop recording before updating."})
                out = git_pull()
                backend.say("git pull: " + out.splitlines()[-1] if out else "git pull done")
                self._json({"ok": True, "output": out + "\n\nRestarting the app..."})
                threading.Thread(target=restart, daemon=True).start()
                return
            if p == "/api/delete_many":
                try:
                    size = int(self.headers.get('Content-Length', 0))
                    if not 0 <= size <= 65536:
                        raise ValueError
                    ids = json.loads(self.rfile.read(size) or b'{}').get('ids', [])
                    if not isinstance(ids, list):
                        raise ValueError
                except (ValueError, TypeError, AttributeError):
                    return self._json({'ok': False, 'message': 'Bad request'}, 400)
                n = sum(bool(backend.delete_swing(str(i))) for i in ids[:500])
                backend.say(f"Deleted {n} swing(s).")
                return self._json({'ok': True, 'deleted': n})
            if p.startswith("/api/delete/"):
                return self._json({"ok": backend.delete_swing(p.rsplit("/", 1)[1])})
            return self._send(404, "Not found", "text/plain")

    return H


def relaunch():
    """Start this app again with the same arguments (after git pull). Linux, Mac and Windows."""
    os.environ["AIBASEBALL_APP_PULLED"] = "1"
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

