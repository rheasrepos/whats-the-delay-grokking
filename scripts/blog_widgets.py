"""Build the interactive widgets for the blog post (ICLR Blog Track, al-folio).

Writes self-contained HTML files (data inlined, no external scripts; one Google Font) into
    blog/assets/html/2026-04-27-rank-cuts-grokking/
so they work on GitHub Pages and are embedded in the post with an <iframe> (see EMBED at the bottom).

    python scripts/blog_widgets.py                       # all five
    python scripts/blog_widgets.py --only timeline,wefourier

Widgets (every number is read from runs/; nothing is fitted or smoothed):
  timeline   one base run: train accuracy, clean test accuracy and losses over training, with a step scrubber.
             Marks: t_mem = first eval with train_acc >= 0.99; T = first eval with test_acc_clean >= 0.95
             (the README's definition). Where a ct32 edit started from this run, its start step is marked.
  rankcut    LASER sweep from runs/*/laser.npz: accuracy after a rank-k SVD cut of one matrix, for every saved
             checkpoint and every k (laser.py; splits 'tr' = training pairs, 'tc' = clean test pairs).
  wefourier  the W_E Fourier edit (ct32 we_four, rule 32) and its controls: wrong frequencies (ct46, rule 46),
             random subspace of the same size and norm (ct47, rule 47a), and the no-edit restart (ct32 restart).
             The spectrum is recomputed from the start checkpoint with train.py's exact recipe; the script checks
             (assert) that the projection's kept share equals the share read off the spectrum.
  landscape  rule 57 D's saved 41 x 41 loss grid on one plane (runs/ct32_..._f0.5_we_four/landscape57D.npz) as a 3-D
             surface you can rotate; marked points from notes/landscape57D.md (same script's table). Descriptive only.
  transfer   the recipe in the transfer settings (p = 97, 2 layers, widths 256 and 512, n = 111 and 115): T for the recipe,
             the shared random control and no edit, read from notes/v_prand.md.
  runviz     tools/runviz restricted to the runs the post uses, metrics only, in the same theme.

Style mirrors raddotcom's src/app.css (.btn and .card: #333 2px borders, square corners; --color-primary #e8711c,
--color-accent #1fa89f; Archivo). Selected buttons and sliders use raddotcom's green (--color-music #2e8b2a), not orange,
so that controls never share a color with the data (Rhea, Dec 9). Written by Claude (Dec 7); the reading of any widget is Rhea's.
"""

import argparse, glob, json, os, re, sys, tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POST = "2026-04-27-rank-cuts-grokking"
OUT = os.path.join(ROOT, "blog", "assets", "html", POST)
RUNS = os.path.join(ROOT, "runs")
BASES = [f"zp113_f03_{w}_s{s}" for w in ("tf", "wd3") for s in (3, 4, 5)]  # rule 32's six base runs
STARTS = ["0.25", "0.5", "0.8"]


# ----------------------------------------------------------------------------------------------- data helpers
def metrics(run):
    d = np.load(os.path.join(RUNS, run, "metrics.npz"))
    return {k: d[k] for k in d.files}


def config(run):
    return json.load(open(os.path.join(RUNS, run, "config.json")))


def first(step, y, thr):
    ok = y >= thr
    return float(step[int(np.argmax(ok))]) if ok.any() else None


def r(a, n=4):
    return [None if not np.isfinite(v) else round(float(v), n) for v in np.asarray(a, dtype=float)]


def sig(a, n=4):
    """Round to n significant figures (losses span 1e-7 .. 30, so fixed decimals would zero them)."""
    return [None if not np.isfinite(v) else float(f"{float(v):.{n}g}") for v in np.asarray(a, dtype=float)]


def exists(run):
    return os.path.exists(os.path.join(RUNS, run, "metrics.npz"))


# ----------------------------------------------------------------------------------------------- page shell
THEME = """
:root{--ink:#000;--muted:#666;--bg:#fff;--bg2:#f9f9f9;--line:#333;--orange:#e8711c;--teal:#1fa89f;--blue:#1f6fb2;--grid:#e6e6e6;--ctl:#2e8b2a}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 'Archivo','Helvetica Neue',Helvetica,Arial,sans-serif}
.wrap{border:2px solid var(--line);padding:14px 16px 12px;max-width:100%}
h3{margin:0 0 2px;font-size:17px;font-weight:700}
.sub{color:var(--muted);font-size:12.5px;margin:0 0 10px}
.controls{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:0 0 10px}
.grp{display:flex;flex-wrap:wrap;gap:4px;align-items:center}
.grp .lab{font-size:12px;color:var(--muted);margin-right:4px}
.btn{background:#333;color:#fff;border:2px solid #333;border-radius:0;padding:4px 10px;font:inherit;font-size:13px;cursor:pointer}
.btn:hover{background:#fff;color:#000}
.btn.on{background:var(--ctl);border-color:var(--ctl);color:#000}
select{border:2px solid #333;border-radius:0;padding:3px 6px;font:inherit;font-size:13px;background:#fff}
input[type=range]{accent-color:var(--ctl);width:100%}
.cards{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.card{border:2px solid var(--line);padding:6px 10px;min-width:110px;background:var(--bg)}
.card .k{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}
.card .v{font-size:20px;font-weight:700;font-variant-numeric:tabular-nums}
.row2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media (max-width:640px){.row2{grid-template-columns:1fr}}
svg text{font-family:inherit}
.note{font-size:12px;color:var(--muted);margin-top:8px}
table{border-collapse:collapse;font-size:12.5px;margin-top:6px}
td,th{border:1px solid #ccc;padding:2px 8px;text-align:right;font-variant-numeric:tabular-nums}
th{background:var(--bg2);font-weight:600}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;margin:2px 0}
.legend i{display:inline-block;width:18px;height:3px;vertical-align:middle;margin-right:5px}
"""

# Small SVG line-chart helper shared by the pages. Axes: x = time (steps), title "Y vs X" set by the caller.
CHART_JS = r"""
const NS='http://www.w3.org/2000/svg';
function el(t,a,p){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
function niceTicks(lo,hi,n){const s=(hi-lo)/n,m=Math.pow(10,Math.floor(Math.log10(s))),f=s/m,st=(f<1.5?1:f<3?2:f<7?5:10)*m;const o=[];for(let i=Math.ceil(lo/st);i*st<=hi+1e-9;i++)o.push(+(i*st).toPrecision(12)||0);return o}
function fmt(v){const a=Math.abs(v);if(a>0&&a<0.01)return v.toExponential(0);return a>=1e4?(v/1e3).toFixed(0)+'k':a>=1e3?(v/1e3).toFixed(1).replace(/\.0$/,'')+'k':+v.toPrecision(3)+''}
function lineChart(box,o){
  box.innerHTML='';const W=box.clientWidth||600,H=o.height||260,m={l:52,r:12,t:26,b:40};
  const svg=el('svg',{width:W,height:H,viewBox:`0 0 ${W} ${H}`},box);
  const xs=[],ys=[];o.series.forEach(s=>s.x.forEach((x,i)=>{const y=s.y[i];if(y==null||(o.xlog&&x<=0)||(o.ylog&&y<=0))return;xs.push(x);ys.push(y)}));
  let [x0,x1]=o.xlim||[Math.min(...xs),Math.max(...xs)],[y0,y1]=o.ylim||[Math.min(...ys),Math.max(...ys)];
  if(x0===x1)x1=x0+1;if(y0===y1)y1=y0+1;
  const tx=o.xlog?v=>Math.log10(v):v=>v,ty=o.ylog?v=>Math.log10(v):v=>v;
  const X=v=>m.l+(tx(v)-tx(x0))/(tx(x1)-tx(x0))*(W-m.l-m.r),Y=v=>H-m.b-(ty(v)-ty(y0))/(ty(y1)-ty(y0))*(H-m.t-m.b);
  const g=el('g',{},svg);
  const ticks=(lo,hi,log)=>log?Array.from({length:Math.floor(Math.log10(hi))-Math.ceil(Math.log10(lo))+1},(_,i)=>Math.pow(10,Math.ceil(Math.log10(lo))+i)):niceTicks(lo,hi,5);
  ticks(x0,x1,o.xlog).forEach(v=>{el('line',{x1:X(v),x2:X(v),y1:m.t,y2:H-m.b,stroke:'#e6e6e6'},g);el('text',{x:X(v),y:H-m.b+14,'text-anchor':'middle','font-size':11,fill:'#666'},g).textContent=fmt(v)});
  ticks(y0,y1,o.ylog).forEach(v=>{el('line',{x1:m.l,x2:W-m.r,y1:Y(v),y2:Y(v),stroke:'#e6e6e6'},g);el('text',{x:m.l-6,y:Y(v)+4,'text-anchor':'end','font-size':11,fill:'#666'},g).textContent=fmt(v)});
  el('rect',{x:m.l,y:m.t,width:W-m.l-m.r,height:H-m.t-m.b,fill:'none',stroke:'#333','stroke-width':2},g);
  el('text',{x:(m.l+W-m.r)/2,y:H-6,'text-anchor':'middle','font-size':12},g).textContent=o.xlabel||'';
  const yl=el('text',{x:12,y:(m.t+H-m.b)/2,'text-anchor':'middle','font-size':12,transform:`rotate(-90 12 ${(m.t+H-m.b)/2})`},g);yl.textContent=o.ylabel||'';
  if(o.title)el('text',{x:m.l,y:16,'font-size':13,'font-weight':700},g).textContent=o.title;
  (o.bands||[]).forEach(b=>el('rect',{x:X(b.x0),y:m.t,width:Math.max(0,X(b.x1)-X(b.x0)),height:H-m.t-m.b,fill:b.color,opacity:b.opacity||.12},g));
  (o.hlines||[]).forEach(h=>el('line',{x1:m.l,x2:W-m.r,y1:Y(h.y),y2:Y(h.y),stroke:h.color||'#999','stroke-dasharray':'4 3'},g));
  o.series.forEach(s=>{let d='',pen=false;s.x.forEach((x,i)=>{const y=s.y[i];if(y==null||(o.xlog&&x<=0)||(o.ylog&&y<=0)||x<x0||x>x1){pen=false;return}d+=(pen?'L':'M')+X(x).toFixed(1)+' '+Y(Math.min(Math.max(y,y0),y1)).toFixed(1);pen=true});
    el('path',{d,fill:'none',stroke:s.color,'stroke-width':s.width||2,'stroke-dasharray':s.dash||'',opacity:s.opacity==null?1:s.opacity},g)});
  (o.vlines||[]).forEach(v=>{if(v.x<x0||v.x>x1)return;el('line',{x1:X(v.x),x2:X(v.x),y1:m.t,y2:H-m.b,stroke:v.color||'#333','stroke-width':v.width||1.5,'stroke-dasharray':v.dash||''},g);
    if(v.label)el('text',{x:X(v.x)+3,y:m.t+12+(v.dy||0),'font-size':11,fill:v.color||'#333'},g).textContent=v.label});
  return {svg,X,Y,m,W,H};
}
function legend(box,items){box.innerHTML=items.map(i=>`<span><i style="background:${i.color};${i.dash?'background:repeating-linear-gradient(90deg,'+i.color+' 0 5px,transparent 5px 8px)':''}"></i>${i.label}</span>`).join('')}
function buttons(box,opts,cur,cb){box.querySelectorAll('.btn').forEach(b=>b.remove());opts.forEach(([v,l])=>{const b=document.createElement('button');b.className='btn'+(v==cur?' on':'');b.textContent=l;b.onclick=()=>{box.querySelectorAll('.btn').forEach(x=>x.classList.remove('on'));b.classList.add('on');cb(v)};box.appendChild(b)})}
"""


def page(title, body, data, script):
    blob = json.dumps(data, separators=(",", ":"))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;600;700&display=swap" rel="stylesheet">
<style>{THEME}</style></head>
<body><div class="wrap">{body}</div>
<script>const DATA={blob};
{CHART_JS}
{script}
addEventListener('resize',()=>{{clearTimeout(window._rt);window._rt=setTimeout(()=>window.draw&&draw(),120)}});
</script></body></html>
"""


def write(name, html):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    open(p, "w").write(html)
    print(f"wrote {os.path.relpath(p, ROOT)}  ({os.path.getsize(p) / 1e3:.0f} kB)")


# ----------------------------------------------------------------------------------------------- 1. timeline
def build_timeline():
    runs = {}
    for w in ("tf", "wd3", "wd0.3"):
        for s in range(6):
            name = f"zp113_f03_{w}_s{s}"
            if not exists(name):
                continue
            M, C = metrics(name), config(name)
            if "test_acc_clean" not in M:  # old base runs: T (clean) is undefined, not 'never'; skip them here
                continue
            st = M["step"]
            starts = {}
            for f in STARTS:
                ct = f"ct32_{name}_f{f}_we_four"
                if exists(ct):
                    starts[f] = config(ct)["start_step"]
            runs[name] = dict(
                wd=C["wd"],
                seed=C["seed"],
                step=r(st, 0),
                train_acc=r(M["train_acc"]),
                test_clean=r(M["test_acc_clean"]),
                train_loss=sig(M["train_loss"]),
                test_loss=sig(M["test_loss"]),
                t_mem=first(st, M["train_acc"], 0.99),
                T=first(st, M["test_acc_clean"], 0.95),
                starts=starts,
            )
    assert runs, "no base runs with test_acc_clean found"
    body = """<h3>Accuracy vs training step: one grokking run</h3>
<p class="sub">Drag the scrubber through training. Clean test pairs are those whose swap (b, a) is not in training.</p>
<div class="controls"><div class="grp"><span class="lab">run</span><select id="run"></select></div>
<div class="grp" id="scale"><span class="lab">x axis</span></div></div>
<input type="range" id="scrub" min="0" max="1" value="0">
<div class="cards"><div class="card"><div class="k">step</div><div class="v" id="c_step"></div></div>
<div class="card"><div class="k">train acc</div><div class="v" id="c_tr" style="color:#1d9e94"></div></div>
<div class="card"><div class="k">clean test acc</div><div class="v" id="c_te" style="color:#d9662a"></div></div>
<div class="card"><div class="k">phase (by definition)</div><div class="v" id="c_ph" style="font-size:15px;padding-top:4px"></div></div></div>
<div class="legend" id="leg"></div>
<div id="acc"></div><div id="loss"></div>
<p class="note">t_mem: first eval with train accuracy &ge; 0.99. T: first eval with clean test accuracy &ge; 0.95.
Dashed lines: where the W_E Fourier edit runs (0.25, 0.5, 0.8 of the plateau) started from this run. Evaluated every 100 steps.
The logged test loss covers all test pairs, including those whose swap is in training; the accuracy curve covers clean pairs only.</p>"""
    script = r"""
const sel=document.getElementById('run');Object.keys(DATA.runs).forEach(k=>{const o=document.createElement('option');o.value=k;o.textContent=`${k}  (wd ${DATA.runs[k].wd}, seed ${DATA.runs[k].seed})`;sel.appendChild(o)});
let cur=Object.keys(DATA.runs)[0],xlog=false,idx=0;
buttons(document.getElementById('scale'),[[false,'linear'],[true,'log']],false,v=>{xlog=v;draw()});
sel.onchange=()=>{cur=sel.value;idx=0;draw()};
const sc=document.getElementById('scrub');sc.oninput=()=>{idx=+sc.value;draw()};
legend(document.getElementById('leg'),[{color:'#1fa89f',label:'training pairs'},{color:'#e8711c',label:'test pairs (accuracy: clean pairs only; loss: all test pairs)'}]);
function draw(){const R=DATA.runs[cur];sc.max=R.step.length-1;sc.value=idx;const s=R.step[idx];
  const v=[{x:s,color:'#333',width:2},{x:R.t_mem,color:'#1d9e94',label:'t_mem',dash:'2 2'},{x:R.T,color:'#d9662a',label:'T',dy:12,dash:'2 2'}]
   .concat(Object.entries(R.starts).map(([f,x])=>({x,color:'#999',dash:'5 4',label:'edit '+f,dy:24}))).filter(z=>z.x!=null);
  const xl=xlog?[100,R.step[R.step.length-1]]:null;
  lineChart(document.getElementById('acc'),{title:'Accuracy vs training step (test = clean pairs)',xlabel:'training step',ylabel:'accuracy (fraction)',xlog,xlim:xl,ylim:[0,1],
    series:[{x:R.step,y:R.train_acc,color:'#1fa89f'},{x:R.step,y:R.test_clean,color:'#e8711c'}],vlines:v,height:250});
  lineChart(document.getElementById('loss'),{title:'Loss vs training step (test = all test pairs)',xlabel:'training step',ylabel:'cross-entropy (nats, log scale)',xlog,xlim:xl,ylog:true,
    series:[{x:R.step,y:R.train_loss,color:'#1fa89f'},{x:R.step,y:R.test_loss,color:'#e8711c'}],vlines:v.slice(0,1),height:200});
  document.getElementById('c_step').textContent=s.toLocaleString();
  document.getElementById('c_tr').textContent=R.train_acc[idx].toFixed(3);
  document.getElementById('c_te').textContent=R.test_clean[idx].toFixed(3);
  document.getElementById('c_ph').textContent=(R.t_mem==null||s<R.t_mem)?'before t_mem':(R.T==null||s<R.T)?'between t_mem and T':'at or after T';
}
draw();
"""
    write("timeline.html", page("Grokking timeline", body, {"runs": runs}, script))


# ----------------------------------------------------------------------------------------------- 2. rank cut
MATS = [("w_out", "W_out"), ("w_u", "W_U"), ("w_l", "W_L = W_U W_out"), ("w_e", "W_E")]
SPLITS = [("tr", "training pairs"), ("tc", "clean test pairs")]


def build_rankcut():
    runs = {}
    for f in sorted(glob.glob(os.path.join(RUNS, "zp113_f03_*_s*", "laser.npz"))):
        name = os.path.basename(os.path.dirname(f))
        L = np.load(f)
        C = config(name)
        ent = dict(wd=C["wd"], seed=C["seed"], step=r(L["step"], 0), ks=[int(k) for k in L["ks"]], kstar=int(L["kstar"]))
        for sp, _ in SPLITS:
            ent[f"base/{sp}"] = r(L[f"base_acc/{sp}"], 3)
            for m, _ in MATS:
                A = L[f"acc/{m}/{sp}"]
                assert A.shape == (len(L["step"]), len(L["ks"])), (name, m, sp, A.shape)
                ent[f"{m}/{sp}"] = (np.round(A * 1000).astype(int)).tolist()  # accuracy in thousandths
        runs[name] = ent
    assert runs, "no runs/zp113_f03_*/laser.npz found"
    body = """<h3>Accuracy after a rank-k cut vs training step</h3>
<p class="sub">Each cell: replace one weight matrix by its best rank-k approximation (SVD) at that checkpoint, no retraining, and score the model.</p>
<div class="controls"><div class="grp"><span class="lab">run</span><select id="run"></select></div>
<div class="grp" id="mat"><span class="lab">matrix</span></div><div class="grp" id="split"><span class="lab">scored on</span></div></div>
<div class="row2"><div><div id="heat"></div><input type="range" id="ck" min="0" max="1" value="0"></div>
<div><div id="slice"></div><input type="range" id="kk" min="0" max="1" value="0"></div></div>
<div class="cards"><div class="card"><div class="k">checkpoint step</div><div class="v" id="c_s"></div></div>
<div class="card"><div class="k">rank k</div><div class="v" id="c_k"></div></div>
<div class="card"><div class="k">acc after cut</div><div class="v" id="c_a" style="color:#d9662a"></div></div>
<div class="card"><div class="k">acc with no cut</div><div class="v" id="c_b"></div></div></div>
<p class="note">Color: accuracy from 0 (white) through orange to 1 (dark). Left slider picks the checkpoint (opens on the last one before the uncut model reaches 0.95 clean test accuracy), right slider picks k.
Data: runs/&lt;run&gt;/laser.npz (src/laser.py). k* marks 2K, twice the number of key frequencies.</p>"""
    script = r"""
const sel=document.getElementById('run');Object.keys(DATA.runs).forEach(k=>{const o=document.createElement('option');o.value=k;o.textContent=`${k}  (wd ${DATA.runs[k].wd}, seed ${DATA.runs[k].seed})`;sel.appendChild(o)});
let cur=Object.keys(DATA.runs)[0],mat='w_out',sp='tc',ci=null,ki=0;
function defci(R){const b=R['base/tc'];let i=b.findIndex(v=>v>=0.95);return i<=0?Math.floor(b.length/2):i-1}
buttons(document.getElementById('mat'),DATA.mats,mat,v=>{mat=v;draw()});
buttons(document.getElementById('split'),DATA.splits,sp,v=>{sp=v;draw()});
sel.onchange=()=>{cur=sel.value;ci=null;draw()};
const ck=document.getElementById('ck'),kk=document.getElementById('kk');ck.oninput=()=>{ci=+ck.value;draw()};kk.oninput=()=>{ki=+kk.value;draw()};
function ramp(a){const s=[[255,255,255],[255,140,66],[51,51,51]];const t=Math.min(1,Math.max(0,a))*2,i=Math.min(1,Math.floor(t)),f=t-i;return `rgb(${s[i].map((c,j)=>Math.round(c+(s[i+1][j]-c)*f)).join(',')})`}
function draw(){const R=DATA.runs[cur],A=R[mat+'/'+sp],n=R.step.length,K=R.ks.length;if(ci==null)ci=defci(R);ck.max=n-1;kk.max=K-1;ck.value=ci;kk.value=ki;
  const box=document.getElementById('heat');box.innerHTML='';const W=box.clientWidth||300,H=260,m={l:52,r:16,t:26,b:40};
  const svg=el('svg',{width:W,height:H},box);el('text',{x:m.l,y:16,'font-size':13,'font-weight':700},svg).textContent='Rank k vs training step';
  const s0=R.step[0],s1=R.step[n-1],XS=v=>m.l+(v-s0)/(s1-s0)*(W-m.l-m.r),edge=i=>i<=0?XS(s0):i>=n?XS(s1):XS((R.step[i-1]+R.step[i])/2),chh=(H-m.t-m.b)/K;
  for(let i=0;i<n;i++)for(let j=0;j<K;j++)el('rect',{x:edge(i),y:H-m.b-(j+1)*chh,width:edge(i+1)-edge(i)+.6,height:chh+.6,fill:ramp(A[i][j]/1000)},svg);
  el('rect',{x:m.l,y:m.t,width:W-m.l-m.r,height:H-m.t-m.b,fill:'none',stroke:'#333','stroke-width':2},svg);
  R.ks.forEach((k,j)=>{if(j%2==0||j==K-1)el('text',{x:m.l-5,y:H-m.b-(j+.5)*chh+4,'text-anchor':'end','font-size':10,fill:'#666'},svg).textContent=k});
  niceTicks(s0,s1,4).forEach(v=>el('text',{x:XS(v),y:H-m.b+14,'text-anchor':'middle','font-size':11,fill:'#666'},svg).textContent=fmt(v));
  el('text',{x:(m.l+W)/2,y:H-6,'text-anchor':'middle','font-size':12},svg).textContent='checkpoint (training step)';
  el('text',{x:12,y:(m.t+H-m.b)/2,'text-anchor':'middle','font-size':12,transform:`rotate(-90 12 ${(m.t+H-m.b)/2})`},svg).textContent='rank k kept';
  el('line',{x1:XS(R.step[ci]),x2:XS(R.step[ci]),y1:m.t,y2:H-m.b,stroke:'#1fa89f','stroke-width':2},svg);
  el('rect',{x:m.l,y:H-m.b-(ki+1)*chh,width:W-m.l-m.r,height:chh,fill:'none',stroke:'#1fa89f','stroke-width':2},svg);
  const ys=A[ci].map(v=>v/1000),base=R['base/'+sp][ci];
  lineChart(document.getElementById('slice'),{title:'Accuracy vs rank k (one checkpoint)',xlabel:'rank k kept (log scale)',ylabel:'accuracy (fraction)',xlog:true,ylim:[0,1],
    series:[{x:R.ks,y:ys,color:'#e8711c'}],hlines:[{y:base,color:'#333'}],vlines:[{x:R.ks[ki],color:'#1fa89f',label:'k = '+R.ks[ki]},{x:R.kstar,color:'#999',dash:'4 3',label:'k*',dy:12}],height:260});
  document.getElementById('c_s').textContent=R.step[ci].toLocaleString();document.getElementById('c_k').textContent=R.ks[ki];
  document.getElementById('c_a').textContent=(A[ci][ki]/1000).toFixed(3);document.getElementById('c_b').textContent=base.toFixed(3);
}
draw();
"""
    write("rankcut.html", page("Rank-cut explorer", body, {"runs": runs, "mats": MATS, "splits": SPLITS}, script))


# ----------------------------------------------------------------------------------------------- 3. W_E Fourier
def we_spectrum(run, ckpt, K):
    """train.py apply_cuts 'fourier' recipe on W_E's token rows, in numpy float64 (same as the torch double code)."""
    import torch

    sd = torch.load(os.path.join(ROOT, ckpt), map_location="cpu")
    sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    W = sd["embed.weight"].double().numpy()
    p = W.shape[0] - 1
    T = W[:p]
    P = (np.abs(np.fft.fft(T, axis=0)) ** 2).sum(1)
    per = np.array([P[j] + P[p - j] for j in range(1, (p - 1) // 2 + 1)])
    top = (np.argsort(-per, kind="stable")[:K] + 1).tolist()
    # torch.argsort(descending) and numpy may break exact ties differently; ties in float64 spectra are not expected
    c = np.arange(p)
    cols = [np.ones(p) / p**0.5]
    for fr in top:
        for v in (np.cos(2 * np.pi * fr * c / p), np.sin(2 * np.pi * fr * c / p)):
            cols.append(v / np.linalg.norm(v))
    Fb = np.stack(cols, 1)
    Tf = Fb @ (Fb.T @ T)
    share_proj = float((Tf**2).sum() / (T**2).sum())
    share_spec = float((P[0] + per[np.array(top) - 1].sum()) / P.sum())
    assert abs(share_proj - share_spec) < 1e-9, (run, share_proj, share_spec)
    # the embedding coordinate (column of W_E) with the largest norm after the edit; shown before and after
    dim = int(np.argmax((Tf**2).sum(0)))
    return dict(
        p=p,
        top=top,
        power0=float(P[0] / P.sum()),
        power=[float(x / P.sum()) for x in per],
        kept=share_proj,
        dim=dim,
        col_full=r(T[:, dim]),
        col_edit=r(Tf[:, dim]),
    )


def curve(run, start):
    M = metrics(run)
    st = M["step"] - start
    return dict(x=r(st, 0), y=r(M["test_acc_clean"], 4), tr=sig(M["train_loss"], 3), te=sig(M["test_loss"], 3),
                T=first(st, M["test_acc_clean"], 0.95))


def v46_table():
    """Cross-check source: notes/v46_rule46_wrongfreq.md (src/v46_summary.py) lists, per base and start, the top-K
    frequencies the edit kept, the edit's T, the three wrong-frequency T's and the restart's T."""
    out, p = {}, os.path.join(ROOT, "notes", "v46_rule46_wrongfreq.md")
    rx = re.compile(r"\| (zp\S+) \| ([\d.]+) \| \[([\d, ]+)\] \| (\d+|none) \| (.+?) \| [^|]+ \| [^|]+ \| [^|]+ \| (\d+|none) \|")
    for line in open(p):
        m = rx.match(line)
        if m:
            wr = [None if v == "none" else float(v) for v in re.findall(r"\]: (\d+|none)", m.group(5))]
            num = lambda v: None if v == "none" else float(v)
            out[(m.group(1), m.group(2))] = dict(top=[int(v) for v in m.group(3).split(",")], T=num(m.group(4)), wrong=wr, restart=num(m.group(6)))
    return out


def build_wefourier():
    cells = {}
    ref = v46_table()
    print(f"  wefourier: cross-checking against {len(ref)} rows of notes/v46_rule46_wrongfreq.md")
    for b in BASES:
        for f in STARTS:
            ed = f"ct32_{b}_f{f}_we_four"
            if not exists(ed):
                print(f"  wefourier: skip {ed} (missing)")
                continue
            C = config(ed)
            K = int(C["cut"].split(":")[1])
            assert C["cut"] == f"w_e:{K}:fourier", C["cut"]
            start = C["start_step"]
            ent = dict(base=b, start=f, start_step=start, K=K, wd=C["wd"])
            ent["spec"] = we_spectrum(b, C["init_from"], K)
            ent["edit"] = curve(ed, start)
            rs = f"ct32_{b}_f{f}_restart"
            ent["restart"] = curve(rs, start) if exists(rs) else None
            ent["wrong"] = [curve(x, start) for x in (f"ct46_{b}_f{f}_we_fwrong{i}" for i in range(3)) if exists(x)]
            ent["rand"] = [curve(x, start) for x in (f"ct47_{b}_f{f}_we_four_rand{i}" for i in range(3)) if exists(x)]
            for x in [ent["restart"]] + ent["wrong"] + ent["rand"]:
                if x is not None:
                    assert config_start_ok(b, f, start), "start mismatch"
            want = ref.get((b, f))
            assert want is not None, f"no row for {b} {f} in notes/v46_rule46_wrongfreq.md"
            assert ent["spec"]["top"] == want["top"], (b, f, ent["spec"]["top"], want["top"])
            assert ent["edit"]["T"] == want["T"], (b, f, "edit T", ent["edit"]["T"], want["T"])
            assert [w["T"] for w in ent["wrong"]] == want["wrong"], (b, f, "wrong T", [w["T"] for w in ent["wrong"]], want["wrong"])
            if ent["restart"] is not None:
                assert ent["restart"]["T"] == want["restart"], (b, f, "restart T", ent["restart"]["T"], want["restart"])
            cells[f"{b}|{f}"] = ent
    assert cells, "no ct32 we_four runs found"
    body = """<h3>The W_E Fourier edit: what it keeps, and what happens next</h3>
<p class="sub">The edit: W_E's token rows are projected onto the constant plus their own top-K Fourier frequencies; all other weights unchanged.
Toggle to see what the edit keeps.</p>
<div class="controls"><div class="grp"><span class="lab">base run</span><select id="base"></select></div>
<div class="grp" id="start"><span class="lab">edit at</span></div><div class="grp" id="view"><span class="lab">W_E</span></div></div>
<div class="row2"><div id="spec"></div><div id="wheel"></div></div>
<div class="cards"><div class="card"><div class="k">K kept</div><div class="v" id="c_k"></div></div>
<div class="card"><div class="k">norm&sup2; kept</div><div class="v" id="c_n" style="color:#d9662a"></div></div>
<div class="card"><div class="k">T after edit</div><div class="v" id="c_te"></div></div>
<div class="card"><div class="k">T, no edit</div><div class="v" id="c_tr"></div></div></div>
<div class="controls"><div class="grp" id="ym"><span class="lab">show</span></div><div class="grp" id="xs"><span class="lab">x axis</span></div></div>
<div class="legend" id="leg"></div><div id="curves"></div><div id="tab"></div>
<p class="note">Spectrum: share of the token rows' squared norm at each frequency j (j and p&minus;j combined), at the edit's start checkpoint,
computed with train.py's recipe. Right: one coordinate of the token embedding (the W_E column with the largest norm after the edit) across all 113 tokens; gray before the edit, orange after.
T: steps from the edit to the first evaluation with clean test accuracy &ge; 0.95. Wrong frequencies (rule 46): K frequencies outside the top K,
norm-matched. Random (rule 47a): a random subspace of the same size and norm. Three draws each.
Loss views: each run's logged training loss and test loss (test loss covers all test pairs, including those whose swap is in training).
Dashed gray line: the unedited checkpoint's own loss, i.e. the value just before any edit. Evaluated every 10 steps; on the log x axis the first point shown is step 10.</p>"""
    script = r"""
const bs=[...new Set(Object.values(DATA.cells).map(c=>c.base))];const sel=document.getElementById('base');
bs.forEach(b=>{const o=document.createElement('option');o.value=b;o.textContent=b.replace(/^zp113_f03_(tf|wd3)_s(\d)$/,(m,w,s)=>'weight decay '+(w=='tf'?1:3)+', seed '+s);sel.appendChild(o)});
let base=bs[0],start='0.25',view='full',xlog=true,anim=1,raf=null,ym='y';
const YM={y:['Clean test accuracy','clean test accuracy'],tr:['Training loss','training loss (nats, log scale)'],te:['Test loss (all test pairs)','test loss, all test pairs (nats, log scale)']};
buttons(document.getElementById('ym'),[['y','clean test accuracy'],['tr','training loss'],['te','test loss (all test pairs)']],ym,v=>{ym=v;draw()});
sel.onchange=()=>{base=sel.value;draw()};
buttons(document.getElementById('start'),[['0.25','0.25 of grok step'],['0.5','0.5'],['0.8','0.8']],start,v=>{start=v;draw()});
buttons(document.getElementById('view'),[['full','full'],['edit','after the edit']],view,v=>{view=v;go()});
buttons(document.getElementById('xs'),[[true,'log'],[false,'linear']],xlog,v=>{xlog=v;draw()});
legend(document.getElementById('leg'),[{color:'#e8711c',label:'edit (own top-K)'},{color:'#1fa89f',label:'wrong frequencies',dash:1},{color:'#1f6fb2',label:'random subspace',dash:1},{color:'#333',label:'no edit (restart)'}]);
function go(){const t0=performance.now(),a0=anim,tgt=view=='edit'?0:1;cancelAnimationFrame(raf);
  const step=t=>{const u=Math.min(1,(t-t0)/600),e=u<.5?2*u*u:1-Math.pow(-2*u+2,2)/2;anim=a0+(tgt-a0)*e;drawTop();if(u<1)raf=requestAnimationFrame(step)};raf=requestAnimationFrame(step)}
function cell(){return DATA.cells[base+'|'+start]}
function drawTop(){const c=cell();if(!c)return;const S=c.spec,keep=new Set(S.top);
  const box=document.getElementById('spec');box.innerHTML='';const W=box.clientWidth||320,H=240,m={l:46,r:8,t:26,b:40};
  const svg=el('svg',{width:W,height:H},box);el('text',{x:m.l,y:16,'font-size':13,'font-weight':700},svg).textContent='Share of norm² vs frequency';
  const n=S.power.length+1,bw=(W-m.l-m.r)/n,vals=[S.power0].concat(S.power),mx=Math.max(...vals);
  vals.forEach((v,j)=>{const kept=j==0||keep.has(j),h=(kept?v:v*anim)/mx*(H-m.t-m.b);
    el('rect',{x:m.l+j*bw+.5,y:H-m.b-h,width:Math.max(1,bw-1),height:h,fill:j==0?'#999':kept?'#e8711c':'#333'},svg)});
  el('rect',{x:m.l,y:m.t,width:W-m.l-m.r,height:H-m.t-m.b,fill:'none',stroke:'#333','stroke-width':2},svg);
  [0,14,28,42,56].forEach(j=>el('text',{x:m.l+(j+.5)*bw,y:H-m.b+14,'text-anchor':'middle','font-size':11,fill:'#666'},svg).textContent=j);
  el('text',{x:(m.l+W)/2,y:H-6,'text-anchor':'middle','font-size':12},svg).textContent='frequency j (0 = constant)';
  el('text',{x:12,y:(m.t+H-m.b)/2,'text-anchor':'middle','font-size':12,transform:`rotate(-90 12 ${(m.t+H-m.b)/2})`},svg).textContent='share of norm² (max = top)';
  const tok=S.col_full.map((_,i)=>i),lim=Math.max(...S.col_full.map(Math.abs),...S.col_edit.map(Math.abs));
  lineChart(document.getElementById('wheel'),{title:`W_E column ${S.dim} vs token value`,xlabel:'token value a (0 to p-1)',ylabel:'embedding coordinate',ylim:[-lim,lim],
    series:[{x:tok,y:S.col_full,color:'#333',width:1.5,opacity:.25+.75*anim},{x:tok,y:S.col_edit,color:'#e8711c',width:2,opacity:1-anim}],height:240});
}
function draw(){const c=cell();if(!c){document.getElementById('curves').textContent='no runs for this cell';return}
  drawTop();document.getElementById('c_k').textContent=c.K;document.getElementById('c_n').textContent=(100*c.spec.kept).toFixed(1)+'%';
  document.getElementById('c_te').textContent=c.edit.T==null?'none':c.edit.T.toLocaleString();
  document.getElementById('c_tr').textContent=c.restart&&c.restart.T!=null?c.restart.T.toLocaleString():'none';
  const S=[];if(c.restart)S.push({x:c.restart.x,y:c.restart[ym],color:'#333'});
  c.rand.forEach(z=>S.push({x:z.x,y:z[ym],color:'#1f6fb2',dash:'2 3',width:1.5}));c.wrong.forEach(z=>S.push({x:z.x,y:z[ym],color:'#1fa89f',dash:'6 3',width:1.5}));
  S.push({x:c.edit.x,y:c.edit[ym],color:'#e8711c',width:2.5});const acc=ym=='y';
  const xmax=Math.max(...S.map(s=>s.x[s.x.length-1]));
  lineChart(document.getElementById('curves'),{title:YM[ym][0]+' vs steps since the edit',xlabel:'steps since the edit'+(xlog?' (log scale)':''),ylabel:YM[ym][1],
    xlog,xlim:xlog?[10,xmax]:[0,xmax],ylim:acc?[0,1]:null,ylog:!acc,series:S,
    hlines:acc?[{y:.95}]:(c.restart&&c.restart[ym][0]>0?[{y:c.restart[ym][0],color:'#999'}]:[]),height:260});
  const row=(l,a)=>`<tr><th style="text-align:left">${l}</th>${a.map(z=>`<td>${z.T==null?'none':z.T}</td>`).join('')}</tr>`;
  document.getElementById('tab').innerHTML=`<table><tr><th style="text-align:left">T (steps)</th><th>1</th><th>2</th><th>3</th></tr>${row('edit',[c.edit])}${row('wrong freq.',c.wrong)}${row('random',c.rand)}${c.restart?row('no edit',[c.restart]):''}</table>`;
}
draw();
"""
    write("wefourier.html", page("W_E Fourier edit", body, {"cells": cells}, script))


def config_start_ok(b, f, start):
    for x in [f"ct32_{b}_f{f}_restart"] + [f"ct46_{b}_f{f}_we_fwrong{i}" for i in range(3)] + [f"ct47_{b}_f{f}_we_four_rand{i}" for i in range(3)]:
        if exists(x) and config(x)["start_step"] != start:
            return False
    return True


# ----------------------------------------------------------------------------------------------- 5. loss surface (3-D)
LAND_RUN = "ct32_zp113_f03_tf_s3_f0.5_we_four"  # rule 57 D: src/landscape57.py D wrote the grid here


def land_points():
    """The four marked points, read from the table src/landscape57.py D wrote (notes/landscape57D.md)."""
    rows = {}
    for line in open(os.path.join(ROOT, "notes", "landscape57D.md")):
        m = re.match(r"\| (edited start|edited end|restart end|base end) \| ([-\d.]+) \| ([-\d.]+) \| ([-\d.]+) \|", line)
        if m:
            rows[m.group(1)] = [float(m.group(i)) for i in (2, 3, 4)]
    assert len(rows) == 4, f"expected 4 marked points in notes/landscape57D.md, found {sorted(rows)}"
    return rows


SURFACE_JS = r"""
const cv=document.getElementById('cv'),box=document.getElementById('box'),tip=document.getElementById('tip'),ctx=cv.getContext('2d');
let yaw=-0.7,pitch=0.75,zmode='loss',showPath=!!DATA.showPath;
buttons(document.getElementById('zv'),[['loss','train loss'],['err','clean test error (1 \u2212 clean accuracy)']],zmode,v=>{zmode=v;draw()});
buttons(document.getElementById('tr'),[[false,'hidden'],[true,'shown (projected)']],showPath,v=>{showPath=v;draw()});
document.getElementById('reset').onclick=()=>{yaw=-0.7;pitch=0.75;draw()};
const PC=DATA.pcol;
legend(document.getElementById('leg'),Object.entries(PC).map(([k,c])=>({color:c,label:k})).concat([{color:'#999',label:DATA.pathLabel}]));
const A=DATA.A,B=DATA.B,nA=A.length,nB=B.length,grid=(r,i,j)=>DATA[r][i][j];
function zval(i,j){if(zmode=='loss'){const v=grid('loss',i,j);return Math.log10(Math.max(v,1e-8))}return grid('err',i,j)}
function zrange(){let lo=1e9,hi=-1e9;for(let i=0;i<nA;i++)for(let j=0;j<nB;j++){const z=zval(i,j);lo=Math.min(lo,z);hi=Math.max(hi,z)}return[lo,hi]}
function interp(x,y){const fi=(x-A[0])/(A[nA-1]-A[0])*(nA-1),fj=(y-B[0])/(B[nB-1]-B[0])*(nB-1);const i=Math.max(0,Math.min(nA-2,Math.floor(fi))),j=Math.max(0,Math.min(nB-2,Math.floor(fj))),u=Math.min(1,Math.max(0,fi-i)),w=Math.min(1,Math.max(0,fj-j));
  return zval(i,j)*(1-u)*(1-w)+zval(i+1,j)*u*(1-w)+zval(i,j+1)*(1-u)*w+zval(i+1,j+1)*u*w}
function col(t){const s=[[78,205,196],[255,255,255],[255,140,66]];t=Math.min(1,Math.max(0,t))*2;const k=Math.min(1,Math.floor(t)),f=t-k;return s[k].map((c,q)=>Math.round(c+(s[k+1][q]-c)*f))}
let proj;
function draw(){const W=box.clientWidth||700,H=Math.round(Math.min(520,W*0.72)),dpr=window.devicePixelRatio||1;cv.width=W*dpr;cv.height=H*dpr;cv.style.width=W+'px';cv.style.height=H+'px';ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);
  const [z0,z1]=zrange(),cx=(A[0]+A[nA-1])/2,cy=(B[0]+B[nB-1])/2,sx=A[nA-1]-A[0],sy=B[nB-1]-B[0],S=Math.max(sx,sy);
  const P=(x,y,z)=>{let X=(x-cx)/S,Y=(y-cy)/S,Z=((z-z0)/(z1-z0||1)-.5)*.6;const c=Math.cos(yaw),s=Math.sin(yaw);let x1=X*c-Y*s,y1=X*s+Y*c;const cp=Math.cos(pitch),sp=Math.sin(pitch);const y2=y1*cp-Z*sp,z2=y1*sp+Z*cp;const sc=Math.min(W,H)*1.05;return[W/2+x1*sc,H/2+z2*-1*sc+0*y2,y2]};
  proj=P;const quads=[];
  for(let i=0;i<nA-1;i++)for(let j=0;j<nB-1;j++){const c=[[i,j],[i+1,j],[i+1,j+1],[i,j+1]].map(([a,b])=>P(A[a],B[b],zval(a,b)));const zm=(zval(i,j)+zval(i+1,j)+zval(i+1,j+1)+zval(i,j+1))/4;quads.push({c,d:c.reduce((s,p)=>s+p[2],0)/4,t:(zm-z0)/(z1-z0||1)})}
  quads.sort((a,b)=>b.d-a.d);
  quads.forEach(q=>{ctx.beginPath();q.c.forEach((p,k)=>k?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.closePath();const [r,g,b]=col(q.t);ctx.fillStyle=`rgb(${r},${g},${b})`;ctx.fill();ctx.strokeStyle='rgba(51,51,51,.35)';ctx.lineWidth=.5;ctx.stroke()});
  const lift=(z1-z0)*.02;
  if(showPath){ctx.beginPath();DATA.traj.forEach((t,k)=>{const p=P(t[1],t[2],interp(t[1],t[2])+lift);k?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1])});ctx.strokeStyle='#999';ctx.lineWidth=2;ctx.setLineDash([4,3]);ctx.stroke();ctx.setLineDash([])}
  window._marks=Object.entries(DATA.pts).map(([k,v])=>{const p=P(v[0],v[1],interp(v[0],v[1])+lift);ctx.beginPath();ctx.arc(p[0],p[1],6,0,7);ctx.fillStyle=PC[k];ctx.fill();ctx.lineWidth=2;ctx.strokeStyle='#000';ctx.stroke();
    ctx.font='600 12px Archivo, Helvetica, sans-serif';ctx.fillStyle='#000';ctx.fillText(k,p[0]+9,p[1]-8);return{k,v,p}});
  ctx.strokeStyle='#333';ctx.lineWidth=2;ctx.strokeRect(1,1,W-2,H-2);
  ctx.font='12px Archivo, Helvetica, sans-serif';ctx.fillStyle='#666';ctx.fillText(zmode=='loss'?`train loss: 1e${z0.toFixed(1)} (teal) to 1e${z1.toFixed(1)} (orange)`:`clean test error: ${z0.toFixed(2)} (teal) to ${z1.toFixed(2)} (orange)`,10,H-10);
}
let drag=null;box.onpointerdown=e=>{drag=[e.clientX,e.clientY,yaw,pitch];box.setPointerCapture(e.pointerId);box.style.cursor='grabbing'};
box.onpointerup=()=>{drag=null;box.style.cursor='grab'};
box.onpointermove=e=>{if(drag){yaw=drag[2]+(e.clientX-drag[0])*0.01;pitch=Math.min(1.45,Math.max(0.1,drag[3]+(e.clientY-drag[1])*0.01));draw();return}
  const r=box.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,h=(window._marks||[]).find(m=>Math.hypot(m.p[0]-x,m.p[1]-y)<9);
  if(h){tip.style.display='block';tip.style.left=(x+12)+'px';tip.style.top=(y+12)+'px';tip.textContent=`${h.k}: x ${h.v[0]}, y ${h.v[1]}, off-plane share ${h.v[2]}`}else tip.style.display='none'};
draw();
"""


def build_landscape():
    D = np.load(os.path.join(RUNS, LAND_RUN, "landscape57D.npz"))
    A, B, Lg, Eg, traj = D["A"], D["B"], D["loss"], D["err"], D["traj"]
    assert Lg.shape == (len(B), len(A)) and Eg.shape == Lg.shape, Lg.shape
    pts = {"base at edit step": [0.0, 0.0, 0.0]}  # the origin of the plane, by construction (landscape57.py D)
    pts.update(land_points())
    assert abs(traj[0][1]) < 1e-9 and abs(traj[0][2]) < 1e-9, "base path should start at the origin"
    data = dict(
        # landscape57.py stores Lg[j, i] for x = A[i], y = B[j]; transpose so that loss[i][j] is at (A[i], B[j])
        A=r(A, 4), B=r(B, 4), loss=[sig(row, 3) for row in Lg.T], err=[r(row, 3) for row in Eg.T],
        shape=list(Lg.shape), traj=[[int(t[0]), round(float(t[1]), 4), round(float(t[2]), 4), round(float(t[3]), 3)] for t in traj],
        pts=pts, origin_step=int(traj[0][0]), showPath=False, pathLabel="base path from the origin (projected)",
        pcol={"base at edit step": "#ccc", "edited start": "#e8711c", "edited end": "#d9662a", "restart end": "#333", "base end": "#1d9e94"},
    )
    body = """<h3>Training loss over one plane through weight space</h3>
<p class="sub">Drag to rotate. Height and color: training loss (log scale), from teal (low) through white to orange (high).
The plane passes through three points of one run (base zp113_f03_tf_s3): the base run at the step where the 0.5 edit was made, the same checkpoint after the edit, and the base run's last checkpoint.</p>
<div class="controls"><div class="grp" id="zv"><span class="lab">height</span></div><div class="grp" id="tr"><span class="lab">base path</span></div>
<div class="grp"><button class="btn" id="reset">reset view</button></div></div>
<div id="box" style="position:relative;touch-action:none;cursor:grab"><canvas id="cv"></canvas>
<div id="tip" style="position:absolute;display:none;pointer-events:none;background:#fff;border:2px solid #333;padding:3px 8px;font-size:12px"></div></div>
<div class="legend" id="leg"></div>
<p class="note">One 2-D slice, chosen through these checkpoints; it is not "the" landscape. x: along (base last &minus; origin); y: along the edit direction made
orthogonal to x; both in units of |base last &minus; origin|. Origin = the base run at step ORIGIN. Points off the plane are drawn at their projection, so the
surface height under them is not their own loss: the edited start and the base end lie on the plane; the edited end is 0.63 and the restart end 0.44 of their
distance from the origin off it; the base path is mostly off it (median 0.92), so it is hidden by default. Data: runs/RUN/landscape57D.npz and
notes/landscape57D.md (src/landscape57.py D, rule 57, descriptive).</p>""".replace("ORIGIN", f"{int(traj[0][0]):,}").replace("RUN", LAND_RUN)
    script = SURFACE_JS
    write("landscape3d.html", page("Loss surface", body, data, script))


# ----------------------------------------------------------------------------------------------- 6-9. circuit-free views
# notes/pipeline.md, Dec 8 (POST HOC, DESCRIPTIVE). Data from src/pathviews.py (runs/<base>/pathviews.npz) and metrics.npz.
PV_BASE = "zp113_f03_tf_s3"


def pv():
    return np.load(os.path.join(RUNS, PV_BASE, "pathviews.npz"))


def events(run):
    M = metrics(run)
    return first(M["step"], M["train_acc"], 0.99), first(M["step"], M["test_acc_clean"], 0.95)


def build_pathplane():
    D = pv()
    st, C, off = D["steps"], D["traj"], D["off"]
    tm, T = events(PV_BASE)
    idx = lambda s: int(np.argmin(np.abs(st - s)))
    for e in (tm, T):  # metrics and checkpoints share the 100-step grid in the real run; say so loudly if not
        if st[idx(e)] != e:
            print(f"  pathplane: WARNING event step {e} has no checkpoint; marking the nearest one, step {st[idx(e)]}")
    pts = {"step 0 (init)": [*C[0], off[0]], f"memorized (t_mem, step {int(st[idx(tm)]):,})": [*C[idx(tm)], off[idx(tm)]],
           f"grokked (T, step {int(st[idx(T)]):,})": [*C[idx(T)], off[idx(T)]], f"last (step {int(st[-1]):,})": [*C[-1], 0.0]}
    data = dict(A=r(D["A"], 4), B=r(D["B"], 4), loss=[sig(row, 3) for row in D["loss"]], err=[r(row, 3) for row in D["err"]],
                traj=[[int(s), round(float(c[0]), 4), round(float(c[1]), 4), round(float(o), 3)] for s, c, o in zip(st, C, off)],
                pts={k: [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 3)] for k, v in pts.items()},
                showPath=True, pathLabel="training path, step 0 to the end (projected)",
                pcol=dict(zip(pts, ["#ccc", "#1fa89f", "#e8711c", "#333"])))
    vs, med = float(D["var_share"]), float(np.median(off[:-1]))
    body = f"""<h3>Training loss around the whole training path</h3>
<p class="sub">Drag to rotate. The plane is spanned by the two directions along which this run's weights moved most during training
(principal components of the path, as in Li et al. 2018). No circuit, frequency or edit is used to choose it. Height and color:
training loss (log scale), teal low, orange high.</p>
<div class="controls"><div class="grp" id="zv"><span class="lab">height</span></div><div class="grp" id="tr"><span class="lab">path</span></div>
<div class="grp"><button class="btn" id="reset">reset view</button></div></div>
<div id="box" style="position:relative;touch-action:none;cursor:grab"><canvas id="cv"></canvas>
<div id="tip" style="position:absolute;display:none;pointer-events:none;background:#fff;border:2px solid #333;padding:3px 8px;font-size:12px"></div></div>
<div class="legend" id="leg"></div>
<p class="note">Run {PV_BASE}. The plane holds {vs:.0%} of the path's variance; checkpoints sit a median {med:.2f} of their distance from the
last checkpoint off the plane, so points are drawn at their projection and the surface under them is not exactly their own loss.
Center = last checkpoint; units = |step 0 &minus; last|. t_mem: first eval with train accuracy &ge; 0.99; T: first with clean test accuracy &ge; 0.95.
The stretch of path between "memorized" and "grokked" is the plateau: training loss stays flat there while the weights keep moving.
One slice, not "the" landscape. POST HOC, descriptive (notes/pipeline.md, Dec 8; src/pathviews.py).</p>"""
    write("pathplane3d.html", page("Training path surface", body, data, SURFACE_JS))


V3_JS = r"""
function view3d(box,render){const cv=document.createElement('canvas');box.appendChild(cv);box.style.position='relative';box.style.touchAction='none';box.style.cursor='grab';
  const ctx=cv.getContext('2d');const st={yaw:-0.6,pitch:0.45};
  function draw(){const W=box.clientWidth||700,H=Math.round(Math.min(480,W*0.7)),dpr=window.devicePixelRatio||1;cv.width=W*dpr;cv.height=H*dpr;cv.style.width=W+'px';cv.style.height=H+'px';ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);
    const P=(x,y,z)=>{const c=Math.cos(st.yaw),s=Math.sin(st.yaw);const x1=x*c-y*s,y1=x*s+y*c;const cp=Math.cos(st.pitch),sp=Math.sin(st.pitch);const y2=y1*cp-z*sp,z2=y1*sp+z*cp;const sc=Math.min(W,H)*0.78;return[W/2+x1*sc,H/2-z2*sc,y2]};
    render(ctx,P,W,H);ctx.strokeStyle='#333';ctx.lineWidth=2;ctx.strokeRect(1,1,W-2,H-2)}
  let drag=null;box.onpointerdown=e=>{drag=[e.clientX,e.clientY,st.yaw,st.pitch];box.setPointerCapture(e.pointerId)};box.onpointerup=()=>drag=null;
  box.onpointermove=e=>{if(!drag)return;st.yaw=drag[2]+(e.clientX-drag[0])*0.01;st.pitch=Math.min(1.5,Math.max(-1.5,drag[3]+(e.clientY-drag[1])*0.01));draw()};
  return{draw,st}}
function axes3d(ctx,P,labels){const L=[[[-.5,-.5,-.5],[.5,-.5,-.5]],[[-.5,-.5,-.5],[-.5,.5,-.5]],[[-.5,-.5,-.5],[-.5,-.5,.5]]];ctx.strokeStyle='#999';ctx.lineWidth=1;ctx.font='12px Archivo, Helvetica, sans-serif';ctx.fillStyle='#666';
  L.forEach((l,i)=>{const a=P(...l[0]),b=P(...l[1]);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();ctx.fillText(labels[i],b[0]+4,b[1])})}
function tokcol(i,p){const s=[[78,205,196],[51,51,51],[255,140,66]],t=2*i/(p-1),k=Math.min(1,Math.floor(t)),f=t-k;return'rgb('+s[k].map((c,q)=>Math.round(c+(s[k+1][q]-c)*f)).join(',')+')'}
"""


def build_cloud():
    D = pv()
    st, X, sh = D["steps"], D["cloud"], D["cloud_share"]
    tm, T = events(PV_BASE)
    lim = np.abs(X).reshape(len(X), -1).max(1).astype(float)  # per checkpoint: each frame is scaled to fill the box; the zoom card says by how much
    data = dict(steps=[int(s) for s in st], X=[[[round(float(v) / lim[t], 3) for v in row] for row in fr] for t, fr in enumerate(X)],
                zoom=r(lim.max() / lim, 2),
                share=r(sh, 3), tm=tm, T=T, axes_share=round(float(D["cloud_axes_share"]), 3))
    body = f"""<h3>Token embeddings vs training step</h3>
<p class="sub">Each dot is one number's embedding (a row of W_E), shown on the three directions along which the final embeddings vary most.
Drag to rotate; play or scrub through training. Color = the number itself, 0 (teal) through 112 (orange).</p>
<div class="controls"><div class="grp"><button class="btn" id="play">play</button></div></div>
<input type="range" id="sc" min="0" max="1" value="0">
<div class="cards"><div class="card"><div class="k">step</div><div class="v" id="c_s"></div></div>
<div class="card"><div class="k">variance in these 3 axes</div><div class="v" id="c_v"></div></div>
<div class="card"><div class="k">zoom vs largest frame</div><div class="v" id="c_z"></div></div>
<div class="card"><div class="k">phase (by definition)</div><div class="v" id="c_p" style="font-size:15px;padding-top:4px"></div></div></div>
<div id="box"></div>
<p class="note">Axes: top 3 principal components of the last checkpoint's centered token rows (they hold {float(D['cloud_axes_share']):.0%} of its
variance), fixed for the whole animation so the directions are comparable across steps. Each frame is rescaled to fill the box
(weight decay shrinks the embeddings a lot); the zoom card gives the factor. Early checkpoints have most of their variance outside these axes
(see the card). Run {PV_BASE}; POST HOC, descriptive (notes/pipeline.md, Dec 8; src/pathviews.py).</p>"""
    script = V3_JS + r"""
const sc=document.getElementById('sc');sc.max=DATA.steps.length-1;let t=0,timer=null;
const V=view3d(document.getElementById('box'),(ctx,P,W,H)=>{axes3d(ctx,P,['PC1','PC2','PC3']);const F=DATA.X[t],p=F.length;
  const pts=F.map((q,i)=>({i,s:P(q[0]*.5,q[1]*.5,q[2]*.5)})).sort((a,b)=>b.s[2]-a.s[2]);
  pts.forEach(o=>{ctx.beginPath();ctx.arc(o.s[0],o.s[1],4,0,7);ctx.fillStyle=tokcol(o.i,p);ctx.fill();ctx.strokeStyle='#000';ctx.lineWidth=.6;ctx.stroke()})});
function draw(){sc.value=t;const s=DATA.steps[t];document.getElementById('c_s').textContent=s.toLocaleString();document.getElementById('c_v').textContent=(100*DATA.share[t]).toFixed(1)+'%';document.getElementById('c_z').textContent='\u00d7'+DATA.zoom[t].toFixed(1);
  document.getElementById('c_p').textContent=(DATA.tm==null||s<DATA.tm)?'before t_mem':(DATA.T==null||s<DATA.T)?'between t_mem and T':'at or after T';V.draw()}
sc.oninput=()=>{t=+sc.value;draw()};
document.getElementById('play').onclick=e=>{if(timer){clearInterval(timer);timer=null;e.target.textContent='play';return}e.target.textContent='pause';
  timer=setInterval(()=>{t=(t+1)%DATA.steps.length;draw()},80)};
draw();
"""
    write("embedcloud.html", page("Embedding cloud", body, data, script))


def build_table():
    import base64

    D = pv()
    st, cor, kind = D["steps"], D["correct"], D["kind"]
    p = int(round(len(kind) ** 0.5))
    assert p * p == len(kind)
    tm, T = events(PV_BASE)
    packed = [base64.b64encode(np.packbits(c).tobytes()).decode() for c in cor]
    acc = {n: r([c[kind == k].mean() for c in cor], 3) for k, n in ((0, "train"), (1, "swap"), (2, "clean"))}
    data = dict(steps=[int(s) for s in st], bits=packed, kind=base64.b64encode(kind.astype(np.uint8).tobytes()).decode(), p=p, acc=acc, tm=tm, T=T)
    body = f"""<h3>Every answer the model gives vs training step</h3>
<p class="sub">Each square is one problem a + b (mod {p}): row a, column b. Teal = answered correctly, orange = wrong.
Scrub or play through training and watch which problems it gets right, and when.</p>
<div class="controls"><div class="grp"><button class="btn" id="play">play</button></div><div class="grp" id="show"><span class="lab">show</span></div></div>
<input type="range" id="sc" min="0" max="1" value="0">
<div class="cards"><div class="card"><div class="k">step</div><div class="v" id="c_s"></div></div>
<div class="card"><div class="k">training pairs</div><div class="v" id="c_tr"></div></div>
<div class="card"><div class="k">swapped pairs</div><div class="v" id="c_sw"></div></div>
<div class="card"><div class="k">clean test pairs</div><div class="v" id="c_cl" style="color:#d9662a"></div></div></div>
<canvas id="cv" style="border:2px solid #333;image-rendering:pixelated;max-width:100%"></canvas>
<p class="note">Training pairs: the 30% the model is trained on. Swapped pairs: test problems whose mirror (b + a) is a training pair.
Clean pairs: test problems whose mirror is also unseen. "Show" greys out the other kinds. Run {PV_BASE}, every saved checkpoint (100 steps apart).
POST HOC, descriptive (notes/pipeline.md, Dec 8; src/pathviews.py).</p>"""
    script = r"""
const p=DATA.p,n=DATA.steps.length,cv=document.getElementById('cv'),ctx=cv.getContext('2d'),sc=document.getElementById('sc');sc.max=n-1;
const kind=Uint8Array.from(atob(DATA.kind),c=>c.charCodeAt(0));const cache={};
function bits(t){if(cache[t])return cache[t];const b=Uint8Array.from(atob(DATA.bits[t]),c=>c.charCodeAt(0)),o=new Uint8Array(p*p);for(let i=0;i<p*p;i++)o[i]=(b[i>>3]>>(7-(i&7)))&1;return cache[t]=o}
let t=0,show='all',timer=null;
buttons(document.getElementById('show'),[['all','all'],['0','training'],['1','swapped'],['2','clean']],show,v=>{show=v;draw()});
const S=4;cv.width=p*S;cv.height=p*S;cv.style.width=Math.min(p*S,600)+'px';
function draw(){sc.value=t;const b=bits(t),img=ctx.createImageData(p*S,p*S);
  for(let i=0;i<p*p;i++){const a=Math.floor(i/p),c=i%p,dim=show!='all'&&kind[i]!=+show;let col=b[i]?[78,205,196]:[255,140,66];if(dim)col=[235,235,235];
    for(let u=0;u<S;u++)for(let v=0;v<S;v++){const k=((a*S+u)*p*S+(c*S+v))*4;img.data[k]=col[0];img.data[k+1]=col[1];img.data[k+2]=col[2];img.data[k+3]=255}}
  ctx.putImageData(img,0,0);document.getElementById('c_s').textContent=DATA.steps[t].toLocaleString();
  document.getElementById('c_tr').textContent=DATA.acc.train[t].toFixed(3);document.getElementById('c_sw').textContent=DATA.acc.swap[t].toFixed(3);document.getElementById('c_cl').textContent=DATA.acc.clean[t].toFixed(3)}
sc.oninput=()=>{t=+sc.value;draw()};
document.getElementById('play').onclick=e=>{if(timer){clearInterval(timer);timer=null;e.target.textContent='play';return}e.target.textContent='pause';timer=setInterval(()=>{t=(t+1)%n;draw()},80)};
draw();
"""
    write("answertable.html", page("Answer table", body, data, script))


def build_metricpath():
    b, f = PV_BASE, os.environ.get("METRICPATH_START", "0.5")  # 0.5 is the registered start; the env var is for code tests only
    runs = [("base run", b, "#333", "")]
    runs += [("edit (own top-K)", f"ct32_{b}_f{f}_we_four", "#e8711c", ""), ("no edit (restart)", f"ct32_{b}_f{f}_restart", "#999", "")]
    runs += [(f"wrong frequencies {i}", f"ct46_{b}_f{f}_we_fwrong{i}", "#1fa89f", "dash") for i in range(3)]
    runs += [(f"random subspace {i}", f"ct47_{b}_f{f}_we_four_rand{i}", "#1f6fb2", "dot") for i in range(3)]
    out = []
    for lab, run, col, sty in runs:
        if not exists(run):
            print(f"  metricpath: skip {run} (missing)")
            continue
        M = metrics(run)
        out.append(dict(label=lab, color=col, style=sty, step=r(M["step"], 0), tr=sig(M["train_loss"]), te=sig(M["test_loss"]), acc=r(M["test_acc_clean"], 4)))
    assert exists(f"ct32_{b}_f{f}_we_four"), f"ct32_{b}_f{f}_we_four is missing"
    start = config(f"ct32_{b}_f{f}_we_four")["start_step"]
    data = dict(runs=out, start=start)
    body = f"""<h3>Each run as a path through train loss, test loss and clean accuracy</h3>
<p class="sub">Every run traced over training in three numbers it logs: training loss, test loss on all test pairs (both log scale) and clean test accuracy (height).
Drag to rotate. The edit and its controls branch off the base run at step {start:,} ({f} of its plateau).</p>
<div class="legend" id="leg"></div><div id="box"></div>
<p class="note">Base run {b}; edit ct32 (own top-K frequencies), restart ct32 (no edit), wrong frequencies ct46 and random subspace ct47 (three draws each), all from the same checkpoint.
Read from each run's metrics.npz; nothing computed. Weight norm is not shown: the continuation runs did not log it. POST HOC, descriptive (notes/pipeline.md, Dec 8).</p>"""
    script = V3_JS + r"""
legend(document.getElementById('leg'),DATA.runs.filter((r,i,a)=>a.findIndex(z=>z.color==r.color)==i).map(r=>({color:r.color,label:r.label.replace(/ \d$/,''),dash:r.style?1:0})));
const all=DATA.runs.flatMap(r=>r.tr.concat(r.te)).filter(v=>v>0),lo=Math.log10(Math.min(...all)),hi=Math.log10(Math.max(...all));
const nx=v=>(Math.log10(Math.max(v,1e-12))-lo)/(hi-lo)-.5;
const V=view3d(document.getElementById('box'),(ctx,P,W,H)=>{axes3d(ctx,P,['train loss (log)','test loss, all test pairs (log)','clean test accuracy']);
  DATA.runs.forEach(r=>{ctx.beginPath();r.step.forEach((s,i)=>{const q=P(nx(r.tr[i]),nx(r.te[i]),r.acc[i]-.5);i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1])});
    ctx.strokeStyle=r.color;ctx.lineWidth=r.label.startsWith('edit')||r.label=='base run'?2.5:1.5;ctx.setLineDash(r.style=='dash'?[6,3]:r.style=='dot'?[2,3]:[]);ctx.stroke();ctx.setLineDash([])});
  ctx.font='11px Archivo, Helvetica, sans-serif';ctx.fillStyle='#666';ctx.fillText(`log axes span 1e${lo.toFixed(1)} to 1e${hi.toFixed(1)}`,10,H-10)});
V.draw();window.draw=V.draw;
"""
    write("metricpath3d.html", page("Run paths", body, data, script))


def build_neurons():
    import base64

    D = pv()
    assert "neuron" in D.files, "run src/pathviews.py --neuron first"
    st, Nr, idx, rules = D["steps"], D["neuron"], D["neuron_idx"], D["neuron_rules"]
    p = int(round(Nr.shape[2] ** 0.5))
    tm, T = events(PV_BASE)
    near = lambda s: int(np.argmin(np.abs(st - s)))
    pick = sorted(set(np.linspace(0, len(st) - 1, 40).round().astype(int).tolist() + [near(tm), near(T)]))
    frames = []
    for i in pick:
        F_ = Nr[i]  # (n_neurons, p*p), ReLU outputs >= 0
        hi = float(F_.max())  # can be exactly 0 (both neurons are off for every input at step 0); the card then shows 0
        q = np.round(F_ / (hi or 1.0) * 255).astype(np.uint8)  # shared scale for both neurons within a frame
        frames.append(dict(step=int(st[i]), hi=round(hi, 4), q=[base64.b64encode(row.tobytes()).decode() for row in q]))
    labels = [f"neuron {int(n)}: {str(rl)}" for n, rl in zip(idx, rules)]
    data = dict(p=p, frames=frames, labels=labels, tm=tm, T=T)
    same = " Both rules picked the same neuron, so it is shown once." if len(idx) == 1 else ""
    body = f"""<h3>Two MLP neurons' activation over every input vs training step</h3>
<p class="sub">Each surface is one neuron: its output (height and color) for every problem a + b, with a along one side and b along the other.
Both neurons share one height scale per frame. Drag to rotate; play or scrub through training.</p>
<div class="controls"><div class="grp"><button class="btn" id="play">play</button></div></div>
<input type="range" id="sc" min="0" max="1" value="0">
<div class="cards"><div class="card"><div class="k">step</div><div class="v" id="c_s"></div></div>
<div class="card"><div class="k">max activation (this frame)</div><div class="v" id="c_h"></div></div>
<div class="card"><div class="k">phase (by definition)</div><div class="v" id="c_p" style="font-size:15px;padding-top:4px"></div></div></div>
<div class="legend" id="leg"></div><div id="box"></div>
<p class="note">Neurons chosen at the last checkpoint by two rules fixed before computing (ties: lowest index): largest norm of the neuron's
outgoing weights, and largest mean activation over all inputs.{same} Activation = the neuron's ReLU output at the '=' position.
Each frame is rescaled to its own maximum (card). {len(pick)} checkpoints: 40 evenly spaced plus t_mem and T. Run {PV_BASE}.
POST HOC, descriptive (notes/pipeline.md, Dec 8; src/pathviews.py --neuron).</p>"""
    script = V3_JS + r"""
const p=DATA.p,n=DATA.frames.length,sc=document.getElementById('sc');sc.max=n-1;let t=0,timer=null;const cache={};
document.getElementById('leg').innerHTML=DATA.labels.map((l,k)=>`<span>${k?'right':'left'}: ${l}</span>`).join('');
function dec(t){if(cache[t])return cache[t];return cache[t]=DATA.frames[t].q.map(s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)))}
function col(v){const s=[[78,205,196],[255,255,255],[255,140,66]],x=v/255*2,k=Math.min(1,Math.floor(x)),f=x-k;return'rgb('+s[k].map((c,q)=>Math.round(c+(s[k+1][q]-c)*f)).join(',')+')'}
const V=view3d(document.getElementById('box'),(ctx,P,W,H)=>{const Q=dec(t),m=Q.length,gap=.12,w=(1-gap*(m-1))/m;const quads=[];
  Q.forEach((g,k)=>{const x0=-.5+k*(w+gap);for(let a=0;a<p-1;a++)for(let b=0;b<p-1;b++){const z=(i,j)=>g[i*p+j]/255*.45-.2;
    const c=[[a,b],[a+1,b],[a+1,b+1],[a,b+1]].map(([i,j])=>P(x0+w*i/(p-1),-w/2+w*j/(p-1),z(i,j)));quads.push({c,d:(c[0][2]+c[2][2])/2,v:(g[a*p+b]+g[a*p+b+1]+g[(a+1)*p+b]+g[(a+1)*p+b+1])/4})}});
  quads.sort((u,v)=>v.d-u.d);quads.forEach(q=>{ctx.beginPath();q.c.forEach((pt,i)=>i?ctx.lineTo(pt[0],pt[1]):ctx.moveTo(pt[0],pt[1]));ctx.closePath();ctx.fillStyle=col(q.v);ctx.fill()});
  ctx.font='12px Archivo, Helvetica, sans-serif';ctx.fillStyle='#666';ctx.fillText('each square: a along one edge, b along the other (0 to '+(p-1)+')',10,H-10)});
function draw(){sc.value=t;const F=DATA.frames[t],s=F.step;document.getElementById('c_s').textContent=s.toLocaleString();document.getElementById('c_h').textContent=F.hi.toFixed(3);
  document.getElementById('c_p').textContent=(DATA.tm==null||s<DATA.tm)?'before t_mem':(DATA.T==null||s<DATA.T)?'between t_mem and T':'at or after T';V.draw()}
sc.oninput=()=>{t=+sc.value;draw()};
document.getElementById('play').onclick=e=>{if(timer){clearInterval(timer);timer=null;e.target.textContent='play';return}e.target.textContent='pause';timer=setInterval(()=>{t=(t+1)%n;draw()},150)};
V.st.yaw=-0.15;V.st.pitch=1.15;draw();
"""
    write("neurons3d.html", page("Neuron surfaces", body, data, script))


# ----------------------------------------------------------------------------------------------- transfer settings
def build_transfer():
    """Recipe vs no edit vs the shared random control in the transfer settings, read from notes/v_prand.md
    (src/v_prand_summary.py; rules 22, 27, 44, 49). The per-base random draws were not run (pipeline.md, Dec 8)."""
    rows, order = [], []
    num = lambda v: None if v.strip() == "never" else float(v)
    for line in open(os.path.join(ROOT, "notes", "v_prand.md")):
        c = [x.strip() for x in line.split("|")]
        if len(c) >= 8 and c[1] not in ("setting", "") and not set(c[1]) <= set("-") and re.fullmatch(r"\d+|never", c[3] or ""):
            rows.append(dict(setting=c[1], run=c[2], recipe=num(c[3]), noedit=num(c[4]), rand=num(c[5])))
            if c[1] not in order:
                order.append(c[1])
    assert len(rows) >= 6 and all(r_["recipe"] is not None for r_ in rows), f"unexpected table in notes/v_prand.md ({len(rows)} rows)"
    data = dict(rows=rows, settings=order)
    body = """<h3>Steps to grok vs setting: the recipe away from where it was designed</h3>
<p class="sub">Each row is one run in a setting the recipe was not tuned on. Three marks per row: the recipe (W_E Fourier edit at a pre-set trigger),
a random subspace of the same size and norm, and no edit. Further left = groks sooner.</p>
<div class="controls"><div class="grp" id="set"><span class="lab">setting</span></div></div>
<div class="legend" id="leg"></div><div id="plot"></div><div id="cnt" class="note"></div>
<p class="note">T = steps from the edit to the first evaluation with clean test accuracy &ge; 0.95. "four" and "tmem" are the two pre-set triggers for when to edit.
The random control here is one draw shared by every base (seed 0); per-base draws were planned but not run. &times; at the right edge = never within the budget;
a mark at the left edge = 0 steps (already at 0.95 at the start). Read from notes/v_prand.md (src/v_prand_summary.py).</p>"""
    script = r"""
let cur=DATA.settings[0];
buttons(document.getElementById('set'),DATA.settings.map(s=>[s,s]),cur,v=>{cur=v;draw()});
legend(document.getElementById('leg'),[{color:'#e8711c',label:'recipe'},{color:'#1f6fb2',label:'random subspace (shared draw)'},{color:'#333',label:'no edit'}]);
function draw(){const R=DATA.rows.filter(r=>r.setting==cur),box=document.getElementById('plot');box.innerHTML='';
  const W=box.clientWidth||600,rh=26,m={l:110,r:26,t:26,b:40},H=m.t+m.b+rh*R.length,svg=el('svg',{width:W,height:H},box);
  const vals=DATA.rows.flatMap(r=>[r.recipe,r.noedit,r.rand]).filter(v=>v!=null&&v>0),lo=Math.pow(10,Math.floor(Math.log10(Math.min(...vals)))),hi=Math.pow(10,Math.ceil(Math.log10(Math.max(...vals))));
  const X=v=>v==null?W-m.r:v<=0?m.l:m.l+(Math.log10(v)-Math.log10(lo))/(Math.log10(hi)-Math.log10(lo))*(W-m.l-m.r);
  el('text',{x:m.l,y:16,'font-size':13,'font-weight':700},svg).textContent='Steps to grok (T) vs run, '+cur;
  for(let k=Math.log10(lo);k<=Math.log10(hi);k++){const v=Math.pow(10,k);el('line',{x1:X(v),x2:X(v),y1:m.t,y2:H-m.b,stroke:'#e6e6e6'},svg);el('text',{x:X(v),y:H-m.b+14,'text-anchor':'middle','font-size':11,fill:'#666'},svg).textContent=fmt(v)}
  el('rect',{x:m.l,y:m.t,width:W-m.l-m.r,height:H-m.t-m.b,fill:'none',stroke:'#333','stroke-width':2},svg);
  el('text',{x:(m.l+W-m.r)/2,y:H-6,'text-anchor':'middle','font-size':12},svg).textContent='T, steps from the edit (log scale)';
  const mark=(v,y,c)=>{if(v==null){el('text',{x:X(v),y:y+4,'text-anchor':'middle','font-size':14,fill:c,'font-weight':700},svg).textContent='×'}else el('circle',{cx:X(v),cy:y,r:5.5,fill:c,stroke:'#000','stroke-width':.8},svg)};
  R.forEach((r,i)=>{const y=m.t+rh*(i+.5);el('text',{x:m.l-8,y:y+4,'text-anchor':'end','font-size':11},svg).textContent=r.run;
    const xs=[r.recipe,r.noedit,r.rand].map(X);el('line',{x1:Math.min(...xs),x2:Math.max(...xs),y1:y,y2:y,stroke:'#bbb'},svg);
    mark(r.noedit,y,'#333');mark(r.rand,y,'#1f6fb2');mark(r.recipe,y,'#e8711c')});
  const lt=(a,b)=>a!=null&&(b==null||a<b),n=R.length;
  document.getElementById('cnt').textContent=`In this setting: recipe sooner than no edit in ${R.filter(r=>lt(r.recipe,r.noedit)).length} of ${n} runs; recipe sooner than the shared random draw in ${R.filter(r=>lt(r.recipe,r.rand)).length} of ${n}.`;
}
draw();
"""
    write("transfer.html", page("Transfer settings", body, data, script))


# ----------------------------------------------------------------------------------------------- 4. runviz
RUNVIZ_THEME = """<style>
:root:root,:root:root[data-theme="dark"]{--bg:#fff;--panel:#fff;--ink:#000;--muted:#666;--line:#333;--accent:#2e8b2a;--grid:#eee;--warn:#000;--warnbg:#f9f9f9}
@media (prefers-color-scheme:dark){:root:root:not([data-theme="light"]){--bg:#fff;--panel:#fff;--ink:#000;--muted:#666;--line:#333;--accent:#2e8b2a;--grid:#eee;--warn:#000;--warnbg:#f9f9f9}}
body{font-family:'Archivo','Helvetica Neue',Helvetica,Arial,sans-serif!important}
*{border-radius:0!important}
aside,.card,.note,.ctx{border-width:2px!important}
nav button{background:#333!important;color:#fff!important;border:2px solid #333!important}
nav button:hover{background:#fff!important;color:#000!important}
nav button.on{background:#2e8b2a!important;border-color:#2e8b2a!important;color:#000!important}
</style>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;600;700&display=swap" rel="stylesheet">
"""


def build_runviz():
    sys.path.insert(0, os.path.join(ROOT, "tools", "runviz"))
    from runviz.build import build

    want = []
    for w, seeds in (("tf", range(6)), ("wd3", range(6)), ("wd0.3", range(3))):
        want += [f"zp113_f03_{w}_s{s}" for s in seeds]
    for pre in ("ct32_", "ct46_", "ct47_"):
        want += [os.path.basename(d) for d in glob.glob(os.path.join(RUNS, pre + "*"))]
    want = sorted(x for x in set(want) if exists(x))
    cfg = json.load(open(os.path.join(ROOT, "runviz.json")))
    cfg["title"] = "Runs used in the post"
    cfg["exclude_npz"] = ["*"]  # metrics.npz only (the main file is always read)
    cfg["note"] = (
        "Base runs (zp113, wd 1 / 3 / 0.3) and the W_E edit runs (ct32 edit and restart, ct46 wrong frequencies, "
        "ct47 random subspace). Metrics only. Anything noticed here is exploratory."
    )
    with tempfile.TemporaryDirectory() as td:
        rd = os.path.join(td, "runs")
        os.makedirs(rd)
        for x in want:
            os.symlink(os.path.join(RUNS, x), os.path.join(rd, x))
        cp = os.path.join(td, "runviz.json")
        json.dump(cfg, open(cp, "w"))
        out = os.path.join(OUT, "runviz.html")
        os.makedirs(OUT, exist_ok=True)
        path, n, mb = build(rd, out, cp)
    html = open(out).read()
    assert html.count("</head>") == 1
    open(out, "w").write(html.replace("</head>", RUNVIZ_THEME + "</head>"))
    print(f"wrote {os.path.relpath(out, ROOT)}  ({n} runs of {len(want)} wanted, {os.path.getsize(out) / 1e6:.1f} MB)")


EMBED = """
<!-- paste where the widget should appear in blog/_posts/2026-04-27-rank-cuts-grokking.md -->
<!-- heights: timeline 780, rankcut 620, wefourier 1020, landscape3d 760, pathplane3d 760, embedcloud 760, answertable 860, metricpath3d 680, neurons3d 760, transfer 560, runviz 900 -->
<div class="l-page">
  <iframe src="{{ 'assets/html/2026-04-27-rank-cuts-grokking/NAME.html' | relative_url }}" frameborder="0" scrolling="auto" height="HEIGHTpx" width="100%"></iframe>
</div>
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default="timeline,rankcut,wefourier,landscape,pathplane,cloud,table,metricpath,neurons,transfer,runviz")
    a = ap.parse_args()
    todo = a.only.split(",")
    for k in todo:
        {"timeline": build_timeline, "rankcut": build_rankcut, "wefourier": build_wefourier, "landscape": build_landscape, "pathplane": build_pathplane, "cloud": build_cloud, "table": build_table, "metricpath": build_metricpath, "neurons": build_neurons, "transfer": build_transfer, "runviz": build_runviz}[k]()
    print(EMBED)
