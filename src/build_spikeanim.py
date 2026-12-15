"""Build the onion-skin spike widget (Dec 14, Rhea's request) from figures/open_search_spikes_holdout_postmem.json
(src/open_search_export.py). Same spikes as figures/open_search_gels.png; animation only.

    python src/build_spikeanim.py  -> blog/assets/html/2026-04-27-rank-cuts-grokking/spikeanim.html
"""
import json
D = json.load(open("figures/open_search_spikes_holdout_postmem.json"))
data = {"runs": D["runs"], "tmem": D["tmem"], "tg": D["tgen_step"],
        "acc": {r: {"t": D["acc"][r]["t"], "s": D["acc"][r]["step"], "c": D["acc"][r]["clean"]} for r in D["runs"]},
        "m": {k: {r: [v["t"], v["h"], v["step"]] for r, v in per.items()} for k, per in D["measures"].items() if k != "dead"}}
HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spike animation</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{--ink:#000;--muted:#666;--bg:#fff;--line:#333;--ctl:#2e8b2a;--wd03:#1c8fb0;--wd3:#e04848;--acc:#2bc416}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 'Archivo','Helvetica Neue',Helvetica,Arial,sans-serif}
.wrap{border:2px solid var(--line);padding:14px 16px 12px;max-width:100%}
h3{margin:0 0 2px;font-size:17px;font-weight:700}
.sub{color:var(--muted);font-size:12.5px;margin:0 0 10px}
.controls{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:0 0 8px}
.grp{display:flex;flex-wrap:wrap;gap:4px;align-items:center}
.grp .lab{font-size:12px;color:var(--muted);margin-right:4px}
.btn{background:#333;color:#fff;border:2px solid #333;border-radius:0;padding:4px 10px;font:inherit;font-size:13px;cursor:pointer}
.btn:hover{background:#fff;color:#000}
.btn.on{background:var(--ctl);border-color:var(--ctl);color:#000}
input[type=range]{accent-color:var(--ctl);width:100%}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;margin:2px 0 6px}
.legend i{display:inline-block;width:3px;height:12px;vertical-align:middle;margin-right:6px}
.status{font-size:12.5px;font-variant-numeric:tabular-nums;margin:2px 0 4px}
canvas{display:block;width:100%}
.note{font-size:12px;color:var(--muted);margin-top:8px}
</style></head>
<body><div class="wrap">
<h3>Spike time vs training step, animated</h3>
<p class="sub">The six held-out runs (p = 113). One row per measure, one tick per spike in its speed of change (tick height = spike height); spikes before 1.5&times; each run's memorization step are ignored. All six runs grok: weight decay 3 at 3,805&ndash;9,596 steps, weight decay 0.3 at 62,455&ndash;71,192. The default x-axis is training steps, the same for every run; "relative to each run's grok" stretches each run differently. <b>Sweep</b> plays training forward and older spikes fade (onion-skin trail). <b>Runs</b> shows one run at a time with the earlier ones as fading ghosts: rows that stay sharp are consistent across runs.</p>
<div class="controls">
 <div class="grp"><span class="lab">Mode</span><button class="btn on" id="mSweep">Sweep</button><button class="btn" id="mRuns">Runs</button></div>
 <div class="grp"><span class="lab">x-axis</span><button class="btn on" id="aSteps">Training steps (log)</button><button class="btn" id="aRel">Relative to each run's grok</button></div>
 <div class="grp"><span class="lab">Weight decay</span><button class="btn on" data-wd="all">Both</button><button class="btn" data-wd="wd0.3">0.3</button><button class="btn" data-wd="wd3">3</button></div>
 <div class="grp"><button class="btn" id="play">Play</button></div>
</div>
<input type="range" id="slider" min="0" max="1000" value="1000">
<div class="status" id="status"></div>
<div class="legend" id="runleg"></div><div class="legend"><span><i style="background:var(--acc);width:14px;height:3px"></i>clean test accuracy</span><span><b>Bold</b> = named before the hold-out run</span></div>
<canvas id="cv"></canvas>
<p class="note">What the data show (descriptive, held-out runs only): most rows spike soon after memorization. The Fourier concentration of W_E and W_U has its largest spike at the grok in all 6 runs. At weight decay 3, the rank and size rows of attention, the MLP and W_U also spike at the grok; at weight decay 0.3 they do not (8 of the 8 measures that split 3 to 3 split by weight decay; a post hoc observation, 3 runs per group). Data: src/open_search_export.py, notes/open_search_spikes_perrun_holdout_postmem.md.</p>
</div>
<script>
const D = __DATA__;
const PRE = new Set(["four/w_e","four/w_u","four/neur","erank/w_u","erank/w_l","erank/w_out","loss/test","fro/w_u","grad/norm","bias/b_in","bias/b_out","wd/sqnorm"]);
const CATS = ["Fourier structure","Attention pattern","Rank (effective, stable)","Size (norm, top singular value)","Training signals"];
function cat(k){ if(k.startsWith("four/")||k==="hs/neur_key")return 0; if(k==="attn_ab")return 1;
  if(k.startsWith("erank/")||k.startsWith("srank/"))return 2; if(k.startsWith("fro/")||k.startsWith("s1/"))return 3; return 4;}
const XMAX = 1.5, runs = D.runs;
const RC = ["#1f6fb2","#1c8fb0","#1fa89f","#c0392b","#d68910","#7d3c98"]; const col = r => RC[runs.indexOf(r)];
// rows grouped by category, sorted by median largest-spike time
const groups = CATS.map(()=>[]);
for (const k in D.m) {
  const bt = runs.map(r => { const v = D.m[k][r]; if(!v||!v[0].length) return null; let i=0; v[1].forEach((h,j)=>{ if(h>v[1][i]) i=j;}); return v[0][i]; }).filter(x=>x!==null).sort((a,b)=>a-b);
  groups[cat(k)].push([bt.length? bt[Math.floor(bt.length/2)] : 9, k]);
}
groups.forEach(g=>g.sort((a,b)=>a[0]-b[0]));
const layout = []; // {type:'head'|'row'|'acc', label, y}
const RH = 11, HH = 20, ACCH = 64;
let y = 6; layout.push({type:'acc', y}); y += ACCH + 8;
CATS.forEach((c,ci)=>{ layout.push({type:'head', label:c, y}); y += HH; groups[ci].forEach(([_,k])=>{ layout.push({type:'row', label:k, y}); y += RH; }); y += 6; });
const H = y + 26;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
let W = 600, L = 118, R = 10;
function resize(){ const dpr = window.devicePixelRatio||1; W = cv.parentElement.clientWidth - 0; L = W < 520 ? 92 : 118;
  cv.width = W*dpr; cv.height = H*dpr; cv.style.height = H+'px'; ctx.setTransform(dpr,0,0,dpr,0,0); draw(); }
let axis = 'steps'; const S0 = Math.log10(200), S1 = Math.log10(1.3e5);
const X = t => axis==='rel' ? L + (W - L - R) * Math.min(t, XMAX) / XMAX : L + (W - L - R) * (Math.log10(Math.max(200, Math.min(t, 1.3e5))) - S0) / (S1 - S0);
const XEND = () => axis==='rel' ? XMAX : 1.3e5;
const pv = (v,i) => axis==='rel' ? v[0][i] : v[2][i];
let mode = 'sweep', wdSel = 'all', pos = 1.0, playing = false, last = 0;
const active = () => runs.filter(r => wdSel==='all' || r.includes(wdSel+'_'));
function draw(){
  ctx.clearRect(0,0,W,H); ctx.font = (W<520? '9px':'10px')+" Archivo, Helvetica, Arial, sans-serif"; ctx.textBaseline='middle';
  const rs = active();
  // which runs and with what alpha
  let runAlpha = {};
  if (mode==='runs') { const k = Math.min(rs.length-1, Math.floor(pos * rs.length - 1e-9)); rs.forEach((r,j)=>{ if(j<=k) runAlpha[r] = j===k ? 1 : Math.pow(0.45, k-j); }); }
  else rs.forEach(r=>runAlpha[r]=1);
  const tNow = mode==='sweep' ? (axis==='rel' ? pos*XMAX : Math.pow(10, S0 + pos*(S1-S0))) : XEND();
  // grok line
  ctx.setLineDash([4,3]); ctx.lineWidth=1;
  if (axis==='rel') { ctx.strokeStyle = '#666'; ctx.beginPath(); ctx.moveTo(X(1),layout[0].y); ctx.lineTo(X(1),H-22); ctx.stroke(); }
  else for (const r in runAlpha) { ctx.strokeStyle = col(r); ctx.globalAlpha = 0.8*runAlpha[r]; ctx.beginPath(); ctx.moveTo(X(D.tg[r]),layout[0].y); ctx.lineTo(X(D.tg[r]),H-22); ctx.stroke(); }
  ctx.globalAlpha = 1; ctx.setLineDash([]);
  for (const it of layout) {
    if (it.type==='acc') {
      ctx.fillStyle='#000'; ctx.textAlign='right'; ctx.fillText('clean acc', L-6, it.y+ACCH/2);
      ctx.strokeStyle='#e6e6e6'; ctx.beginPath(); ctx.moveTo(L,it.y+ACCH); ctx.lineTo(W-R,it.y+ACCH); ctx.moveTo(L,it.y); ctx.lineTo(W-R,it.y); ctx.stroke();
      for (const r in runAlpha) { const a = D.acc[r]; ctx.strokeStyle = '#2fd10f'; ctx.globalAlpha = 0.55*runAlpha[r]; ctx.lineWidth=1.6; ctx.beginPath(); let st=false;
        for (let i=0;i<a.t.length;i++){ const xv = axis==='rel'? a.t[i] : a.s[i]; if(xv>tNow||xv>XEND()) break; if(axis!=='rel' && xv<200) continue; const px=X(xv), py=it.y+ACCH*(1-a.c[i]); st? ctx.lineTo(px,py):ctx.moveTo(px,py); st=true; } ctx.stroke(); }
      ctx.globalAlpha=1; ctx.lineWidth=1; continue; }
    if (it.type==='head') { ctx.fillStyle='#000'; ctx.textAlign='left'; ctx.font='600 '+(W<520?'10px':'11.5px')+' Archivo, Helvetica, Arial, sans-serif'; ctx.fillText(it.label, L, it.y+HH/2+2);
      ctx.font=(W<520?'9px':'10px')+' Archivo, Helvetica, Arial, sans-serif'; continue; }
    ctx.textAlign='right'; ctx.fillStyle = '#333'; ctx.font = (PRE.has(it.label)?'700 ':'')+(W<520?'9px':'10px')+' Archivo, Helvetica, Arial, sans-serif'; ctx.fillText(it.label, L-6, it.y+RH/2);
    const per = D.m[it.label]; const rl = Object.keys(runAlpha);
    rl.forEach((r,j)=>{ const v = per[r]; if(!v) return; const t=v[0], h=v[1]; ctx.fillStyle = col(r);
      for (let i=0;i<t.length;i++){ const xv = pv(v,i); if (xv>XEND() || xv>tNow) continue;
        let a = runAlpha[r]; if (mode==='sweep') { const age = axis==='rel' ? (tNow - xv)/0.12 : (Math.log10(tNow) - Math.log10(xv))/0.12; a *= Math.max(0.10, Math.exp(-age)); }
        const hh = 2 + (RH-2)*h[i]; ctx.globalAlpha = a; ctx.fillRect(X(xv)-0.8, it.y + (RH-hh)/2, 1.8, hh); } });
    ctx.globalAlpha = 1;
  }
  // axis
  const ay = H-20; ctx.strokeStyle='#333'; ctx.beginPath(); ctx.moveTo(L,ay); ctx.lineTo(W-R,ay); ctx.stroke(); ctx.fillStyle='#333'; ctx.textAlign='center';
  if (axis==='rel') for (let t=0;t<=XMAX+1e-9;t+=0.25){ ctx.beginPath(); ctx.moveTo(X(t),ay); ctx.lineTo(X(t),ay+4); ctx.stroke(); ctx.fillText(t.toFixed(2).replace(/0$/,''), X(t), ay+11); }
  else for (const t of [300,1000,3000,10000,30000,100000]) { ctx.beginPath(); ctx.moveTo(X(t),ay); ctx.lineTo(X(t),ay+4); ctx.stroke(); ctx.fillText(t>=1000? (t/1000)+'k' : String(t), X(t), ay+11); }
  ctx.textAlign='right'; ctx.fillText(axis==='rel' ? 'training step / that run\'s clean grok step (1 = the grok; each run stretched differently)' : 'training step (log scale); dashed = each run\'s grok, in its color', W-R, H-3);
  // playhead
  if (mode==='sweep') { ctx.strokeStyle='#2e8b2a'; ctx.lineWidth=2; ctx.beginPath(); ctx.moveTo(X(tNow),layout[0].y); ctx.lineTo(X(tNow),ay); ctx.stroke(); ctx.lineWidth=1; }
  const st = document.getElementById('status');
  if (mode==='sweep') st.textContent = axis==='rel' ? ('Training step / grok step: ' + tNow.toFixed(2)) : ('Training step: ' + Math.round(tNow).toLocaleString('en-US') + '  (weight decay 3 groks at 3,805-9,596; weight decay 0.3 at 62,455-71,192)');
  else { const k = Math.min(rs.length-1, Math.floor(pos*rs.length-1e-9)); st.textContent = 'Run ' + (k+1) + ' of ' + rs.length + ': ' + rs[k] + ' (earlier runs fade)'; }
}
const slider = document.getElementById('slider');
slider.oninput = () => { pos = Math.max(0.001, slider.value/1000); draw(); };
function setMode(m){ mode=m; document.getElementById('mSweep').classList.toggle('on',m==='sweep'); document.getElementById('mRuns').classList.toggle('on',m==='runs'); pos = 1; slider.value=1000; draw(); }
function setAxis(a){ axis=a; document.getElementById('aSteps').classList.toggle('on',a==='steps'); document.getElementById('aRel').classList.toggle('on',a==='rel'); draw(); }
document.getElementById('aSteps').onclick=()=>setAxis('steps'); document.getElementById('aRel').onclick=()=>setAxis('rel');
document.getElementById('mSweep').onclick=()=>setMode('sweep'); document.getElementById('mRuns').onclick=()=>setMode('runs');
document.querySelectorAll('[data-wd]').forEach(b=>b.onclick=()=>{ wdSel=b.dataset.wd; document.querySelectorAll('[data-wd]').forEach(x=>x.classList.toggle('on',x===b)); draw(); });
const pb = document.getElementById('play');
function tick(ts){ if(!playing) return; const dt = Math.min(0.05,(ts-last)/1000); last=ts;
  pos += dt * (mode==='sweep' ? 0.09 : 0.35); if (pos>1){ pos = mode==='sweep'?1:1; playing=false; pb.textContent='Play'; }
  slider.value = Math.round(pos*1000); draw(); if(playing) requestAnimationFrame(tick); }
pb.onclick = () => { playing = !playing; pb.textContent = playing?'Pause':'Play'; if(playing){ if(pos>=0.999) pos=0.001; last=performance.now(); requestAnimationFrame(tick);} };
document.getElementById('runleg').innerHTML = runs.map(r => '<span><i style="background:'+col(r)+'"></i>'+(r.includes('wd0.3')?'wd 0.3':'wd 3')+', seed '+r.split('_s').pop()+' (grok at '+Math.round(D.tg[r]).toLocaleString('en-US')+')</span>').join('');
window.addEventListener('resize', resize); resize();
</script>
</body></html>'''
open("blog/assets/html/2026-04-27-rank-cuts-grokking/spikeanim.html", "w").write(HTML.replace("__DATA__", json.dumps(data, separators=(",", ":"))))
print("wrote spikeanim.html")
