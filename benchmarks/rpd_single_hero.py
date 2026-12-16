"""Single-hero experiment, adapted from Git benchmarks/rpd_reference.py."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor,cho_solve,solve_triangular
from scipy.special import ndtr
from concurrent.futures import ProcessPoolExecutor
D,K,N=24,10,50
DOE,STEPS,CONF=80,50,128
PAIRS=np.array([(i,j) for i in range(D) for j in range(i+1,D)])
class World:
 def __init__(self,seed):
  g=np.random.default_rng(seed)
  self.a=g.normal(size=(D,K))/np.sqrt(D); self.b=g.normal(size=(D,K))/np.sqrt(D)
  self.a[:,5:]*=.8; self.b[:,5:]*=.8
  self.target=g.uniform(-.8,.8,K); self.weights=g.uniform(.5,1.5,K); self.weights[3:5]=0
  xy=np.array([(x,y) for x in np.linspace(-1,1,10) for y in np.linspace(-1,1,5)])
  self.spatial=np.linalg.cholesky(np.exp(-cdist(xy,xy,'sqeuclidean')/.35)+1e-6*np.eye(N)); self.mix=g.normal(size=(K,K))/np.sqrt(K)
  g=np.random.default_rng(seed*100000+50000)
  self.cm=.35*g.normal(size=(CONF,1,K))+.55*(.65*(self.spatial@g.normal(size=(CONF,N,K))@self.mix)+.35*g.normal(size=(CONF,N,K))); self.cy=.2*g.normal(size=(CONF,N))
 def nominal(self,r): return r@self.a+.5*np.sin(2*r@self.b)
 def perf(self,m):
  z=m-self.target; return 1/(1+(z*z)@self.weights/self.weights.sum()+.125*(z[...,0]+z[...,1])**2)
 def confirm(self,r):
  y=self.perf(self.nominal(r)+self.cm)+self.cy; return np.array([np.median(y,axis=1).mean(),np.quantile(y,.98,axis=1).mean()])
def sample(w,r,seed):
 g=np.random.default_rng(seed)
 m=w.nominal(r)+.55*(.65*(w.spatial@g.normal(size=(N,K))@w.mix)+.35*g.normal(size=(N,K)))+.35*g.normal(size=K)
 y=w.perf(m)+.2*g.normal(size=N)+.05*g.normal(size=N); v=m+.15*g.normal(size=(N,K)); order=np.argsort(y)
 ids=np.r_[order[-1],g.choice(order[-5:-1],1,replace=False),g.choice(order[:5],2,replace=False),g.choice(order[5:-5],6,replace=False)]
 return np.average(v[ids],axis=0,weights=[1,4,2.5,2.5]+[40/6]*6),v[order[-1]],y

def propose(x,means,heroes,i):
 # Only this wafer's hero defines the target; history learns recipe->physical mean.
 mu=x.mean(0); sd=np.maximum(x.std(0),1e-8); z=(x-mu)/sd; ym=means.mean(0)
 b=np.linalg.solve(z.T@z+10*np.eye(D),z.T@(means-ym))/sd[:,None]
 r=x[i]; scale=np.maximum(np.std(means,axis=0),.15); B=b/scale; delta=(heroes[i]-means[i])/scale
 A=B[PAIRS]; gram=A@A.transpose(0,2,1)+.15*np.eye(2); rhs=A@delta
 steps=np.linalg.solve(gram,rhs[...,None])[...,0]; steps*=np.minimum(1,.5/np.maximum(np.linalg.norm(steps,axis=1),1e-12))[:,None]
 c=np.broadcast_to(r,(len(PAIRS),D)).copy(); c[np.arange(len(PAIRS))[:,None],PAIRS]+=steps
 c=np.clip(c,-1,1); score=np.sum(((c-r)@B-delta)**2,axis=1)+.15*np.sum((c-r)**2,axis=1); score[cdist(c,x).min(1)<1e-7]=np.inf
 return c[score.argmin()]
def kernel(x,y):
 d=np.sqrt(5)*cdist(x,y)/3.; return (1+d+d*d/3)*np.exp(-d)
def bo(x,y,g,n,reserved):
 base=x[np.argsort(y)[-5:]]; size=384; c=base[g.integers(len(base),size=size)].copy()
 i=g.integers(D,size=size); j=(i+g.integers(1,D,size=size))%D; rad=g.choice([.25,.5,1.,2.],size=size); ang=g.uniform(0,2*np.pi,size)
 c[np.arange(size),i]+=rad*np.cos(ang); c[np.arange(size),j]+=rad*np.sin(ang)
 c=np.unique(np.clip(c,-1,1),axis=0); c=c[cdist(c,x).min(1)>1e-7]
 k=kernel(x,x); L=cho_factor(k+.3*np.eye(len(x)),lower=True,check_finite=False); alpha=cho_solve(L,(y-y.mean())/max(y.std(),1e-6),check_finite=False)
 cross=kernel(x,c); v=solve_triangular(L[0],cross,lower=True,check_finite=False); mu=cross.T@alpha; var=np.maximum(1-(v*v).sum(0),1e-8); best=(k@alpha).max(); out=[]
 for _ in range(n):
  pp=np.array(reserved+out)
  if len(pp):
   vp=solve_triangular(L[0],kernel(x,pp),lower=True,check_finite=False); cp=kernel(c,pp)-v.T@vp; vv=kernel(pp,pp)-vp.T@vp+.3*np.eye(len(pp)); var2=np.maximum(var-np.sum(cp*np.linalg.solve(vv,cp.T).T,1),1e-8)
  else: var2=var
  sd=np.sqrt(var2); z=(mu-best)/sd; ei=(mu-best)*ndtr(z)+sd*np.exp(-z*z/2)/np.sqrt(2*np.pi)
  for q in reserved+out: ei[np.linalg.norm(c-q,axis=1)<.15]=-np.inf
  out.append(c[np.argmax(ei)])
 return out

def run(seed):
 w=World(seed); initial=np.random.default_rng(seed+100000).uniform(-1,1,(DOE,D)); init=list(zip(*[sample(w,r,seed*100000+1000+i) for i,r in enumerate(initial)])); cache={}; rows=[]
 def cf(r):
  key=r.tobytes()
  if key not in cache: cache[key]=w.confirm(r)
  return cache[key]
 for method in ['BO','hero_raw','hero_gp']:
  x=initial.copy(); means,heroes,p=map(np.stack,init); g=np.random.default_rng(seed+200000); vals=np.array([cf(r) for r in x]); gain=gap=beat=np.nan
  for t in range(STEPS+1):
   y=np.median(p,axis=1); best=vals[vals[:,0].argmax()]; rows.append(dict(seed=seed,method=method,split=t,median=best[0],p98=best[1],local_gain=gain,ref_gap=gap,rpd_record=beat))
   if t==STEPS: break
   if method=='BO': candidates=bo(x,y,g,4,[])
   else:
    if method=='hero_raw': i=y.argmax()
    else:
     k=kernel(x,x); L=cho_factor(k+.3*np.eye(len(x)),lower=True,check_finite=False); i=(k@cho_solve(L,y-y.mean(),check_finite=False)).argmax()
    q=propose(x,means,heroes,i); qv=cf(q)[0]; gain=qv-vals[i,0]; gap=best[0]-vals[i,0]; beat=float(qv>best[0]); candidates=[q]+bo(x,y,g,3,[q])
   nm,nh,np_=map(np.stack,zip(*[sample(w,v,seed*100000+1000+len(x)+j) for j,v in enumerate(candidates)])); x=np.vstack((x,candidates)); means=np.concatenate((means,nm)); heroes=np.concatenate((heroes,nh)); p=np.concatenate((p,np_)); vals=np.vstack((vals,[cf(q) for q in candidates]))
 return rows
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=32); ap.add_argument('--workers',type=int,default=5); ap.add_argument('--out',default='rpd_single_hero.csv'); a=ap.parse_args(); rows=[]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for i,r in enumerate(pool.map(run,range(200,200+a.seeds))):
   rows.extend(r); print('completed',i+1,flush=True); pd.DataFrame(rows).to_csv(a.out,index=False)
