import re
N='2026-12-15-rm7722-whats-the-delay'; p=f'blog/_posts/{N}.md'; s=open(p).read()
def rep(o,n,c=1):
    global s; k=s.count(o); assert k==c,(k,o[:80]); s=s.replace(o,n)
IMG=lambda f: f'{{% include figure.liquid path="assets/img/{N}/{f}.png" class="img-fluid" %}}'
def fig(f,cap): return f'\n{IMG(f)}\n<div class="caption">\n  {cap}\n</div>\n'
def pop(summary,body): return f'\n<details markdown="1">\n<summary><b>{summary}</b> (click to open)</summary>\n\n{body}\n\n</details>\n'
def runname(r):
    m=re.search(r'zp(\d+)_f03_(tf|wd3|wd0\.3)_s(\d+)',r)
    if not m: return r
    wd={'tf':'1','wd3':'3','wd0.3':'0.3'}[m.group(2)]
    return f'wd {wd}, seed {m.group(3)}'+('' if m.group(1)=='113' else f', n = {m.group(1)}')
def mdtable(rows): return '\n'.join('| '+' | '.join(r)+' |' for r in [rows[0],['---']*len(rows[0])]+rows[1:])
def readtab(f,start_pat=None):
    L=open(f'notes/{f}.md').read().split('\n'); out=[]; on=start_pat is None
    for l in L:
        if start_pat and start_pat in l: on=True; continue
        if on and l.startswith('|'):
            c=[x.strip() for x in l.strip().strip('|').split('|')]
            if set(''.join(c))<=set('-: '): continue
            out.append(c)
        elif on and out and not l.startswith('|'): break
    return out

# ---- 0. strip old figure titles (renumbered at the end)
s=re.sub(r'<p style="margin-bottom:4px"><b>Figure \d+\. [^<]*</b></p>\n','',s)

# ---- 1. move "Which parts of the transformer drive the delay" before negative results
i=s.index('## Which parts of the transformer drive the delay'); j=s.index('## Related work')
blk=s[i:j]; s=s[:i]+s[j:]
k=s.index('## Important negative results'); s=s[:k]+blk+s[k:]
rep('  - name: "Which parts of the transformer drive the delay"\n','')
rep('  - name: "Important negative results: what the m-g plateau is not"\n','  - name: "Which parts of the transformer drive the delay"\n  - name: "Important negative results: what the m-g plateau is not"\n')

# ---- 2. headline table colors
G,R,A='#2e8b2a','#c0392b','#d68910'
i=s.index('| Question | Result |'); j=s.index('\n\n',i); T=s[i:j].split('\n'); new=T[:2]
cols=[R,A,G,R,R,G]; marks={G:'✓',R:'✗',A:'~'}
for r,c in zip(T[2:],cols):
    q,res=[x.strip() for x in r.strip().strip('|').split(' | ',1)]
    new.append(f'| {q} | <span style="color:{c}">{marks[c]} {res}</span> |')
s=s[:i]+'\n'.join(new)+'\n\n<div class="caption">Green ✓: the effect asked about is there (the edit or method works); red ✗: it is not; amber ~: mixed.</div>'+s[j:]

# ---- 3. failed table key + sparse-subnetwork sentence
rep('| The method works at 20% and 15% training data |','| The method works at 20% and 15% training data |')
i=s.index('| Prediction | What came out |'); j=s.index('\n\n',i)
s=s[:j]+'\n\n<div class="caption">Red ✗: the prediction failed; amber ~: mixed or unresolved.</div>'+s[j:]
rep('It jumps up at the grok in all 12.\n','It jumps up at the grok in all 12. Neurons doing more of the same thing is consistent with, but not a test of, a small subnetwork carrying the solution, as in lottery tickets <d-cite key="frankle2019lottery"></d-cite> and the grokking tickets of Minegishi et al. <d-cite key="minegishi2023bridging"></d-cite>; testing it would mean pruning neurons at the grok and checking accuracy.\n')

# ---- 4. answer table smaller
rep('''  <iframe src="{{ 'assets/html/2026-12-15-rm7722-whats-the-delay/answertable.html' | relative_url }}" frameborder="0" scrolling="auto" height="860px" width="100%">''',
    '''  <iframe src="{{ 'assets/html/2026-12-15-rm7722-whats-the-delay/answertable.html' | relative_url }}" frameborder="0" scrolling="auto" height="ANSH" width="100%" style="max-width:600px;display:block;margin:0 auto">''')

# ---- 5. key note on cell counts
rep('<div class="caption">Which part of the model this section uses: the 1-layer transformer; colors match the matrix colors in the figures.</div>',
    '<div class="caption">Which part of the model this section uses: the 1-layer transformer; colors match the matrix colors in the figures. The grids are drawn small for readability, so their cell counts do not match the real sizes; the labels give the real shapes.</div>')

# ---- 6. edit_vs_cut after the edit key
rep('<div class="caption">Which part of the model this section changes: $W_E$ only.</div>\n',
    '<div class="caption">Which part of the model this section changes: $W_E$ only.</div>\n'+fig('edit_vs_cut','Illustration on a toy 113 × 16 matrix, not run data. Top: a LASER cut keeps the top-$k$ singular directions, learned from the matrix itself. Bottom: the Fourier edit keeps fixed cos/sin waves at the top-$K$ frequencies plus the constant. Both keep a small subspace; they differ in where it comes from.'))

# ---- 7. gradient share at end of "Where is the delay?"
g=readtab('grad57'); rows=[['base run','key frequencies','grok step','random-subspace level','0.1','0.25','0.5','0.8','1.0']]
for c in g[1:]: rows.append([runname(c[0])]+c[1:])
gtxt=('\nIs the training signal already pointed at the circuit during the plateau? Mostly not. The share of the gradient on $W_E$ that falls in the subspace the finished circuit uses rises only slowly, from near the level a random subspace of that size would get (0.044-0.080) to 0.115-0.278 at 0.8 of the grok, and then jumps to 0.43-0.62 at the grok (6 fresh runs, descriptive; the subspace uses hindsight).\n'
      +fig('grad_share_we',"Share of $W_E$'s gradient (left), its actual change between checkpoints (middle) and its weights (right) that lies in the final circuit's subspace, vs training step / grok step (log scale; dotted line = the grok). Dashed: the share a random subspace of that size would hold, $(2K+1)/p$. Legend: tf = weight decay 1, wd3 = weight decay 3, s = seed.")
      +pop('Table: share of the gradient / actual update / weights in the circuit subspace, by fraction of the grok', 'Each cell: gradient share / actual-update share / weight share at the checkpoint nearest that fraction of the grok.\n\n'+mdtable(rows)))
k=s.index('## Hypothesis: Editing the embedding ends the plateau'); s=s[:k]+gtxt+'\n'+s[k:]

# ---- 8. speedup table under two_timescale caption
sp=readtab('pct_speedups','## W_E edit and controls vs restart')
sp[0]=['edit at (fraction of grok)','own Fourier: % of restart time saved','own Fourier: times faster','wrong Fourier: % saved','random subspace: % saved']
anchor='Left: seeds 0-2, where the pattern was noticed; right: seeds 3-5, the fresh test.\n</div>\n'
rep(anchor, anchor+pop('Table: how much faster than the restart', mdtable(sp)+'\n\nFresh seeds 3-5, weight decay 1 and 3 (6 base runs per row). Across all 18 cells the own-frequency edit saves 75-98% (median 96%) of the restart\'s time.'))

# ---- 9. post-edit first 1000 steps after refit paragraph
i=s.index('After the edit the model first refits the training set'); j=s.index('\n',i)
s=s[:j+1]+fig('post_edit_first1000','Clean test accuracy, Fourier concentration of $W_U$ and effective rank of $W_L$ vs training steps after an edit at 0.5 of the grok (seeds 0-2, weight decay 1 and 3; one line per base run; checkpoints every 100 steps). Orange: $W_E$ Fourier edit; blue: random projection of the same size and norm; grey: no edit (restart). Medians after the edit: clean accuracy 0.04, then 0.50 after 100 steps and 0.96 after 200; $W_U$\'s Fourier concentration 0.20, 0.51 (300 steps), 0.79 (1,000); $W_L$\'s effective rank 49, 34 (300), 14 (1,000). The readout reorganizes after the embedding and keeps cleaning after the grok; the restart stays flat. Descriptive.')+s[j+1:]

# ---- 10. which frequencies figure + medians
i=s.index('### Which frequencies the circuit ends with'); j=s.index('\n## ',i)
med=[['edit','edit at 0.25','edit at 0.5','edit at 0.8'],
     ['own frequencies (n = 6 each)','1.00 / 1.00 / 0.00','1.00 / 1.00 / 0.00','1.00 / 1.00 / 0.00'],
     ['wrong frequencies (n = 18 each)','1.00 / 0.00 / 0.00','1.00 / 0.00 / 0.00','0.50 / 0.50 / 0.00']]
s=s[:j]+'\n'+fig('freq_final_keys',"Share of the finished circuit's key frequencies that are the model's own top frequencies at the edit (orange), the wrong frequencies the edit kept (purple), or neither (grey); mean over runs. Fresh seeds 3-5, weight decay 1 and 3. The later the wrong-frequency edit, the more the circuit returns to its own frequencies.")+pop('Table: medians (share of the final key frequencies in the kept set / in the original top K / in neither)', mdtable(med))+s[j:]

# ---- 11. hold/zero schematic
rep('applied after every training step. The figure below shows the result for every run.',
    'applied after every training step.\n'+fig('holdzero_schematic','Schematic. Hold fixes the key part of $W_E$ at its value when the intervention starts; zero removes it after every step. In both, the rest of $W_E$ and every other weight keep training.')+'\nThe figure below shows the result for every run.')
hz=readtab('pct_speedups','## Hold and zero vs restart')
hz[0]=['condition','% longer than the restart','never reached 0.95']
i=s.index('### Removing it from the trained model')
s=s[:i]+pop('Table: how much longer than the restart', mdtable(hz)+'\n\nFresh seeds 3-5, weight decay 1 and 3 (6 base runs); negative = sooner than the restart. "Shared draw" = one random subspace used for all six runs.')+'\n'+s[i:]

# ---- 12. method timeline + composite keys + robustness
rep('All four values (17.9, 10.3, 0.192, 15.2%) were fixed once on seeds 0-2 and never changed afterwards.\n',
    'All four values (17.9, 10.3, 0.192, 15.2%) were fixed once on seeds 0-2 and never changed afterwards.\n'+fig('method_timeline','Schematic, not run data: where the method acts on a training run. It waits for memorization ($t_{mem}$), edits $W_E$ at the trigger, and the edited run (dotted) groks long before the unedited one.'))
kz=readtab('keys55'); rows=[['n','run','clean accuracy','K','key frequencies (strongest first)','keys sharing a factor with n','share of all frequencies sharing a factor']]
for c in kz[1:]: rows.append([c[0],runname(c[1]),c[3],c[4],c[5],c[6],c[7]])
rb=readtab('robust55','## 55b: recipe sooner than its controls')
rb[0]=['setting','compared with','sooner at first crossing of 0.95','sooner if it must stay above 0.95']
for c in rb[1:]:
    c[0]=c[0].replace('rule 22, seeds 3-5','fresh seeds 3-5'); c[1]={'rand0':'random subspace','restart':'no edit (restart)'}.get(c[1],c[1])
i=s.index('Where it stops: at 20% training data')
s=s[:i]+pop('Table: key frequencies at composite moduli', mdtable(rows)+'\n\nFor composite $n$, $\\mathbb{Z}_n$ has no frequencies that are special for being prime; 5 of the 20 key frequencies share a factor with $n$, against 23-35% of all frequencies, so the circuits do not prefer them.')+pop('Table: does the method still win if the grok must last?', mdtable(rb)+'\n\nCells = base run × trigger. "Stay above 0.95" counts the grok only once clean accuracy never drops below 0.95 again in the run. Across settings, the own-frequency edit reaches 0.018-0.246 of the restart\'s time and a random subspace 0.097-0.713 (fresh seeds 3-5).')+'\n'+s[i:]

# ---- 13. mode connectivity under bezier
rep('Left: pairs sharing at most 2/3 of their key frequencies; right: more.\n</div>\n',
    'Left: pairs sharing at most 2/3 of their key frequencies; right: more.\n</div>\n'+pop('Barrier vs shared key frequencies: the pre-registered test','The prediction was that the straight-line loss barrier between a base run and its edited continuation is low when they share key frequencies and high when they do not. It held for 15 of 18 edited lines (pass). Across the edited lines the barrier tracks key-frequency overlap (Spearman $\\rho = -0.56$), not the ratio of weight norms ($+0.15$); restart lines, which never leave one trajectory, have barriers of at most 0.126.'))

# ---- 14. pythia pop-up in Limitations
py=readtab('pythia_edit'); py[0]=['Pythia checkpoint (step)','periodic share of number embeddings (random level)','accuracy: no edit','Fourier edit','random','SVD','top token over whole vocabulary: no edit','Fourier edit']
rep('A test on Pythia-160m hit a floor and says nothing yet about language models.',
    'A test on Pythia-160m hit a floor and says nothing yet about language models.'+pop('Table: the edit in Pythia-160m', mdtable(py)+'\n\nAccuracy on all 2,500 two-shot prompts $a + b$ with $a, b \\in \\{0, \\dots, 49\\}$, scored over the 99 answer tokens (or, last two columns, the whole vocabulary); random = mean of 3 draws. Descriptive, no prediction made. Below 4% everywhere, so it cannot show an effect.').replace('\n','\n  ').rstrip()+'\n')

# ---- 15. sign tests in Limitations
st=readtab('signtests'); rows=[['claim','runs','p','Holm-adjusted p']]
for c in st[1:]:
    cl=c[1].replace('recipe','the method').replace('tmem trigger','time trigger').replace(', tmem',', time trigger').replace('four trigger','Fourier trigger').replace(', four',', Fourier trigger').replace(' (seed 0)','').replace('(cells)','')
    row=[cl,c[2],c[3],c[4]]
    if float(c[4])<0.05: row=[f'**{x}**' for x in row]
    rows.append(row)
rep('3 of 41 cited counts survive a Holm-corrected sign test.',
    '3 of 41 cited counts survive a Holm-corrected sign test.'+pop('Table: sign tests for every count cited', 'One-sided sign test, $p = P(X \\geq k)$ with $X \\sim \\text{Binomial}(n, 1/2)$, Holm-adjusted across all 41. The smallest possible $p$ is 1/8 for 3 runs and 1/64 for 6, so no single 6-run test can survive the correction; bold rows survive it.\n\n'+mdtable(rows)).replace('\n','\n  ').rstrip()+'\n')

# ---- 16. transition windows in early signals appendix
tw=readtab('transition_windows'); tw[0]=['measure','starts (10%)','halfway (50%)','finishes (90%)','starts before accuracy does']
i=s.index('### Rules and decision log')
s=s[:i]+pop('Table: when each measure moves, relative to the grok', 'Step / grok step after which each measure\'s progress stays at least 10%, 50% or 90% of the way to its final value; median (range) over 12 base runs.\n\n'+mdtable(tw))+'\n'+s[i:]

# ---- 17. cut-then-train speedups in appendix
ct=readtab('pct_speedups','## Cut-then-train vs restart')
ct[0]=['start (fraction of grok)','what was cut','runs','% of the restart\'s remaining time saved','slower than restart in']
for c in ct[1:]: c[1]={'wu_val':'$W_U$, rank picked on validation','wout_val':'$W_{out}$, rank picked on validation','wu_2K':'$W_U$, rank $2K$'}.get(c[1],c[1])
i=s.index('### Early signals that need no hindsight')
s=s[:i]+pop('Table: how much a cut saves before training continues', mdtable(ct))+'\n'+s[i:]

# ---- 18. figure titles
T={'report_actII':'Steps to grok after the edit vs when it was made, by condition','report_transfer':'Steps to grok vs setting: the method on new seeds and settings',
'pathplane_contour':'The training path of one run, on its two main directions of movement','clean_loss_heatmap':'Loss on each problem vs training step: training pairs vs clean test pairs',
'answertable':'Which problems the model gets right vs training step','summary_fig1_training':'Accuracy vs training step for the base runs',
'open_search':'When each of about 48 measures changes fastest, per held-out run','open_search_gels_main':'Spike times of the main measures vs training step, all six runs',
'spikeanim':'Spike times vs training step, animated','plateau_story_scaled':'Key measures vs training step, with every plateau stretched to the same length',
'embedcloud':'Token embeddings vs training step (3D, with suggested views)','wefourier':'The W_E Fourier edit: what it keeps, and what happens next',
'two_timescale':'Steps to grok after the edit vs when it was made','holdzero':'Steps to grok with the key part held or zeroed vs untouched',
'transfer':'Steps to grok vs setting: method, random subspace, no edit','bezier51':'Training loss along the path from a base run to its edited continuation',
'summary_fig5_q2_rank':'Best cut rank vs 2K, and what the extra directions hold','checkin_rule15':'Non-circuit share: before a rank-2K cut, right after it, and at the end of training',
'laser_timing':'Overlap of the top singular directions with the circuit vs training step','sharpness':'Sharpness (top Hessian eigenvalue) vs training step',
'barlow_r':'Neuron redundancy vs training step, relative to the grok','neurons3d':"Two MLP neurons' output over every input vs training step",
'rankcut':'Accuracy after a rank-k cut vs training step','cut_train_km':'Share of runs not yet grokked vs steps since the cut',
'checkin_rule16':'Steps saved by a cut before training, by start point and matrix','aligned_average':'Six measures vs training step, aligned to the grok',
'open_search_gels_rest':'Spike times of the other 31 measures vs training step','plateau_story_steps':'Key measures vs training step (log scale), not stretched',
'plateau_story_aligned':'Key measures vs training step divided by grok step',
'edit_vs_cut':'LASER rank cut vs W_E Fourier edit: where the kept subspace comes from','grad_share_we':"Share of W_E's gradient, update and weights in the circuit's subspace vs training step",
'post_edit_first1000':'Accuracy, W_U Fourier concentration and W_L rank vs steps after the edit','freq_final_keys':'Which frequencies the circuit ends with vs edit condition and time',
'holdzero_schematic':'Holding vs zeroing the key part of W_E (schematic)','method_timeline':'The method on a training run: accuracy vs steps (schematic)'}
L=s.split('\n'); out=[]; n=0; prev=False
for l in L:
    m=re.search(r'/'+N+r'/(\w+)\.(png|html)',l) if ('figure.liquid' in l or '<iframe' in l) else None
    if m and not m.group(1).startswith('key_'):
        if not prev: n+=1; out.append(f'<p style="margin-bottom:4px"><b>Figure {n}. {T[m.group(1)]}</b></p>')
        prev=True
    elif l.strip(): prev=False
    out.append(l)
s='\n'.join(out); open(p,'w').write(s); print('figures',n)
