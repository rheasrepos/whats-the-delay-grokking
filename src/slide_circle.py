import torch, numpy as np, sys, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt; import palette as PALM
c=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
p=113; k=29; WE=c['embed.weight'][:p].double().numpy(); WE=WE-WE.mean(0)
t=np.arange(p); C=np.cos(2*np.pi*k*t/p); S=np.sin(2*np.pi*k*t/p)
uc=WE.T@C; us=WE.T@S; uc/=np.linalg.norm(uc); us/=np.linalg.norm(us)
x=WE@uc; y=WE@us; r=np.hypot(x,y).mean(); x/=r; y/=r
# fraction of each row's norm explained by this plane
frac=((x*r)**2+(y*r)**2).sum()/(WE**2).sum()
fig=plt.figure(figsize=(16,9),dpi=120); fig.patch.set_facecolor('white')
ax=fig.add_axes([0.02,0.1,0.5,0.8]); ax.set_aspect('equal')
th=np.linspace(0,2*np.pi,400); ax.plot(np.cos(th),np.sin(th),color='#ddd',lw=1,zorder=0)
sc=ax.scatter(x,y,c='#bbbbbb',s=38,zorder=2,edgecolor='k',linewidth=.3)
a,b=10,30; s=(a+b)%p
for n,col,lab in [(a,'#ff8c42','a = 10'),(b,'#3498db','b = 30'),(s,'#4caf3f','a + b = 40')]:
    ax.annotate('',xy=(x[n],y[n]),xytext=(0,0),arrowprops=dict(arrowstyle='-|>',color=col,lw=2.5),zorder=3)
    ax.text(1.18*x[n],1.18*y[n],lab,color=col,fontsize=15,ha='center',va='center',fontweight='bold')

# ---- angle arcs, each measured from the ray to token 0
th0=np.arctan2(y[0],x[0])
ta=(k*a)%p; tb=(k*b)%p; ts=(k*(a+b))%p
ax.plot([0,1.0*np.cos(th0)],[0,1.0*np.sin(th0)],ls='--',color='#555',lw=1.2,zorder=1)
ax.text(0.62*np.cos(th0)+0.02,0.62*np.sin(th0)-0.07,'0 (start)',fontsize=11,color='#555')
def spiral(t_start,t_len,r0,r1,col):
    tt=np.linspace(0,t_len,300); rr=np.linspace(r0,r1,300)
    X=rr*np.cos(t_start+tt); Y=rr*np.sin(t_start+tt)
    ax.plot(X[:-8],Y[:-8],color=col,lw=3.2,zorder=4)
    ax.annotate('',xy=(X[-1],Y[-1]),xytext=(X[-9],Y[-9]),arrowprops=dict(arrowstyle='-|>',color=col,lw=3),zorder=5)
    return t_start+t_len
A=2*np.pi*ta/p; B=2*np.pi*tb/p; Sx=2*np.pi*ts/p
def arc(t_len,r,col):
    tt=np.linspace(0,t_len,300); X=r*np.cos(th0+tt); Y=r*np.sin(th0+tt)
    ax.plot(X[:-6],Y[:-6],color=col,lw=3.2,zorder=4)
    ax.annotate('',xy=(X[-1],Y[-1]),xytext=(X[-7],Y[-7]),arrowprops=dict(arrowstyle='-|>',color=col,lw=3),zorder=5)
    m=t_len/2; return r*np.cos(th0+m), r*np.sin(th0+m)
ma=arc(A,0.28,'#ff8c42'); mb=arc(B,0.44,'#3498db'); ms=arc(Sx,0.60,'#4caf3f')
ax.text(ma[0]-0.14,ma[1]+0.05,r'$\theta_a$',fontsize=17,color='#ff8c42',fontweight='bold',ha='center')
ax.text(mb[0]*1.18,mb[1]*1.18,r'$\theta_b$',fontsize=17,color='#3498db',fontweight='bold',ha='center')
ax.text(ms[0]*1.15+0.05,ms[1]*1.15,r'$\theta_{a+b}$',fontsize=17,color='#4caf3f',fontweight='bold',ha='center')
ax.text(-1.42,-1.38,(r'$\theta_a = %d/113$ turn,  $\theta_b = %d/113$ turn' '\n' r'$\theta_a+\theta_b = %d/113 = $ 1 full turn $+\ %d/113 = \theta_{a+b}$')%(ta,tb,ta+tb,ts),fontsize=13)

for n in [0,1,2,3,4]:
    ax.text(1.1*x[n],1.1*y[n],str(n),fontsize=12,color='#222',ha='center',va='center')
ax.set_xlim(-1.45,1.45); ax.set_ylim(-1.45,1.45); ax.axis('off')
ax.set_title(f'Each number a, read from the trained embedding $W_E$\n(projected on its frequency-{k} cos/sin directions; angles measured from number 0)',fontsize=14)
tx=fig.add_axes([0.54,0.08,0.45,0.84]); tx.axis('off')
lines=[
(0.95,r'$\mathbf{Numbers\ become\ angles}$',20),
(0.86,r'$a\ \mapsto\ \theta_a = w a,\qquad w=\dfrac{2\pi k}{p}=\dfrac{2\pi\cdot %d}{113}$'%k,17),
(0.74,r'$\mathbf{Adding\ numbers\ =\ adding\ angles}$',20),
(0.65,r'$\cos(w(a+b)) = \cos wa\,\cos wb - \sin wa\,\sin wb$',17),
(0.57,r'$\sin(w(a+b)) = \sin wa\,\cos wb + \cos wa\,\sin wb$',17),
(0.45,r'$\mathbf{Wrapping\ at\ p\ is\ a\ full\ turn}$',20),
(0.36,r'$w\cdot p = 2\pi k\ \Rightarrow\ \cos(w(a+b+p)) = \cos(w(a+b))$',17),
(0.24,r'$\mathbf{Reading\ out\ the\ answer}$',20),
(0.15,r'$\mathrm{logit}(c)\approx\sum_{k\in\mathrm{keys}}\cos(w_k(a+b-c))$',17),
(0.06,r'largest (all terms $=1$) exactly when $c\equiv a+b \ (\mathrm{mod}\ p)$',15),
]
for yv,s_,fs in lines: tx.text(0,yv,s_,fontsize=fs,va='center')
fig.text(0.04,0.03,f'Run zp113_f03_tf_s3, final checkpoint (step 30,000); key frequencies 29, 11, 41, 23. Points normalized to unit mean radius; this plane holds {100*frac:.0f}% of $W_E$\'s squared norm. Math: Nanda et al. 2023.',fontsize=10,color='#555')
fig.savefig('slide_circle.png',facecolor='white')
print('frac',frac)
