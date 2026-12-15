"""Exploratory widget for Table 12 (key frequencies at composite moduli). Reads notes/keys55.md.
    python src/build_composite_widget.py -> blog/assets/html/2026-12-15-rm7722-whats-the-delay/composite.html"""
import json, re
rows = [[x.strip() for x in l.strip().strip("|").split("|")] for l in open("notes/keys55.md") if l.startswith("| 11")]
runs = []
for r in rows:
    m = re.search(r"_s(\d+)$", r[1])
    runs.append({"n": int(r[0]), "seed": int(m.group(1)), "acc": r[3], "keys": json.loads(r[5])})
HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Composite moduli</title><style>
body{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:0;padding:12px;color:#222;background:#fff}
h3{margin:0 0 4px;font-size:16px}.sub{font-size:12px;color:#555;margin:0 0 10px}
.btn{border:1px solid #333;background:#fff;padding:4px 9px;margin:2px;border-radius:4px;cursor:pointer;font-size:12px}
.btn.on{background:#333;color:#fff}.row{margin:6px 0}.note{font-size:12px;color:#444;margin-top:8px}
.wrap{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-start}
</style></head><body>
<h3>Key frequencies vs frequency, at composite moduli</h3>
<p class="sub">Pick a run, then click any frequency k to see where it puts the numbers 0 to n-1 on a circle (angle 2&pi;ka/n).</p>
<div class="row" id="runs"></div>
<svg id="strip" width="100%" height="92"></svg>
<div class="wrap"><svg id="clock" width="300" height="300"></svg><div id="info" class="note" style="max-width:360px"></div></div>
<p class="note"><span style="color:#e8711c;font-weight:bold">Orange</span>: the run's key frequencies (strongest first in the info box). <span style="color:#999;font-weight:bold">Grey ticks</span>: frequencies that share a factor with n (111 = 3 &times; 37, 115 = 5 &times; 23). Across the six runs, 5 of the 20 key frequencies share a factor with n; 23-35% of all frequencies do. Descriptive.</p>
<script>
const RUNS=__RUNS__;
const gcd=(a,b)=>b?gcd(b,a%b):a;
let cur=0, k=null;
const NS='http://www.w3.org/2000/svg';
function el(t,a,p){const e=document.createElementNS(NS,t);for(const x in a)e.setAttribute(x,a[x]);p&&p.appendChild(e);return e}
function drawStrip(){const r=RUNS[cur],n=r.n,K=(n-1)/2|0,s=document.getElementById('strip');s.innerHTML='';
 const W=s.clientWidth||700,x=f=>20+(f-1)/(K-1)*(W-40);
 el('line',{x1:20,x2:W-20,y1:50,y2:50,stroke:'#bbb'},s);
 for(let f=1;f<=K;f++){const sh=gcd(f,n)>1,key=r.keys.includes(f);
  const t=el('rect',{x:x(f)-3,y:key?30:sh?40:44,width:6,height:key?40:sh?20:12,fill:key?'#e8711c':sh?'#999':'#ddd',style:'cursor:pointer'},s);
  if(sh&&key)el('rect',{x:x(f)-3,y:72,width:6,height:4,fill:'#999'},s);
  t.onclick=()=>{k=f;drawClock()};
  if(key){const tx=el('text',{x:x(f),y:22,'text-anchor':'middle','font-size':11,fill:'#e8711c'},s);tx.textContent=f}}
 [1,K].forEach(f=>{const tx=el('text',{x:x(f),y:88,'text-anchor':'middle','font-size':10,fill:'#666'},s);tx.textContent=f});
 const tx=el('text',{x:W/2,y:88,'text-anchor':'middle','font-size':10,fill:'#666'},s);tx.textContent='frequency k (click one)';}
function drawClock(){const r=RUNS[cur],n=r.n,s=document.getElementById('clock');s.innerHTML='';if(k==null)k=r.keys[0];
 const d=gcd(k,n),pos={};
 el('circle',{cx:150,cy:150,r:110,fill:'none',stroke:'#ddd'},s);
 for(let a=0;a<n;a++){const q=(k*a)%n;pos[q]=(pos[q]||0)+1;const th=2*Math.PI*q/n-Math.PI/2;
  const c=`hsl(${200-160*a/(n-1)},70%,45%)`;el('circle',{cx:150+110*Math.cos(th),cy:150+110*Math.sin(th),r:3.2,fill:c,opacity:.8},s)}
 const t=el('text',{x:150,y:150,'text-anchor':'middle','font-size':13},s);t.textContent='k = '+k;
 const t2=el('text',{x:150,y:168,'text-anchor':'middle','font-size':11,fill:'#666'},s);t2.textContent=(n/d)+' distinct positions';
 document.getElementById('info').innerHTML=`<b>n = ${n}, seed ${r.seed}</b> (clean accuracy ${r.acc}). Key frequencies, strongest first: <b style="color:#e8711c">${r.keys.join(', ')}</b>.<br><br>`+
  `Frequency <b>${k}</b>: gcd(${k}, ${n}) = ${d}. `+(d>1?`It shares a factor with n, so the ${n} numbers land on only ${n/d} spots of the circle, ${d} numbers per spot; this frequency alone cannot tell those numbers apart.`:`It shares no factor with n, so every number gets its own spot on the circle.`)+
  `<br><br>Color of each dot = the number a, from blue (0) to orange (${n-1}).`}
function drawRuns(){const b=document.getElementById('runs');b.innerHTML='';RUNS.forEach((r,i)=>{const e=document.createElement('button');e.className='btn'+(i==cur?' on':'');e.textContent=`n = ${r.n}, seed ${r.seed}`;e.onclick=()=>{cur=i;k=null;drawRuns();drawStrip();drawClock()};b.appendChild(e)})}
drawRuns();drawStrip();drawClock();addEventListener('resize',drawStrip);
</script></body></html>"""
open("blog/assets/html/2026-12-15-rm7722-whats-the-delay/composite.html", "w").write(HTML.replace("__RUNS__", json.dumps(runs)))
print(runs)
