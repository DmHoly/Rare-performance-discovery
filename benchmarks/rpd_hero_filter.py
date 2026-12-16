"""Physical single-hero filter; requires rpd_single_hero.py."""
from rpd_single_hero import *
TRI=np.triu_indices(K); W=np.array([1,4,2.5,2.5]+[40/6]*6)
def sample_extended(w,r,seed):
 g=np.random.default_rng(seed)
 m=w.nominal(r)+.55*(.65*(w.spatial@g.normal(size=(N,K))@w.mix)+.35*g.normal(size=(N,K)))+.35*g.normal(size=K)
 true=w.perf(m); y=true+.2*g.normal(size=N)+.05*g.normal(size=N); v=m+.15*g.normal(size=(N,K)); order=np.argsort(y)
 ids=np.r_[order[-1],g.choice(order[-5:-1],1,replace=False),g.choice(order[:5],2,replace=False),g.choice(order[5:-5],6,replace=False)]
 return v[ids],y[ids],y,true[ids[:2]]-np.median(true)
def features(z): return np.concatenate([z,z[...,TRI[0]]*z[...,TRI[1]]],axis=-1)
def select(v,py,i):
 mask=np.arange(len(v))!=i; train=v[mask]; yy=py[mask]
 center=np.average(train.reshape(-1,K),axis=0,weights=np.tile(W,len(train)))
 scale=np.maximum(np.sqrt(np.average((train.reshape(-1,K)-center)**2,axis=0,weights=np.tile(W,len(train)))),.15)
 phi=features((train-center)/scale); phi-=np.average(phi,axis=1,weights=W)[:,None,:]
 dy=yy-np.average(yy,axis=1,weights=W)[:,None]
 A=(phi*np.sqrt(W)[None,:,None]).reshape(-1,phi.shape[-1]); Y=(dy*np.sqrt(W)).ravel()
 coef=np.linalg.solve(A.T@A+np.diag(np.r_[np.full(K,10.),np.full(len(TRI[0]),30.)]),A.T@Y)
 pred=features((v[i]-center)/scale)@coef; scores=pred[:2]-np.average(pred,weights=W); j=int(np.argmax(scores))
 return j,float(scores[j]),float(scores[0])
def run_filtered(seed,steps=50):
 w=World(seed); initial=np.random.default_rng(seed+100000).uniform(-1,1,(DOE,D)); init=list(zip(*[sample_extended(w,r,seed*100000+1000+i) for i,r in enumerate(initial)])); cache={}; rows=[]
 def cf(r):
  key=r.tobytes()
  if key not in cache: cache[key]=w.confirm(r)
  return cache[key]
 for method in ['filter_raw','filter_gp']:
  x=initial.copy(); v,py,p,truth=map(np.stack,init); g=np.random.default_rng(seed+200000); vals=np.array([cf(r) for r in x]); info={}
  for t in range(steps+1):
   y=np.median(p,axis=1); best=vals[vals[:,0].argmax()]; rows.append(dict(seed=seed,method=method,split=t,median=best[0],p98=best[1],**info))
   if t==steps: break
   if method=='filter_raw': i=y.argmax()
   else:
    k=kernel(x,x); L=cho_factor(k+.3*np.eye(len(x)),lower=True,check_finite=False); i=(k@cho_solve(L,y-y.mean(),check_finite=False)).argmax()
   j,score,rawscore=select(v,py,i); accepted=score>=.02
   means=np.average(v,axis=1,weights=W); heroes=v[:,0].copy(); qraw=propose(x,means,heroes,i); rawgain=cf(qraw)[0]-vals[i,0]
   info=dict(accepted=int(accepted),switch=int(j!=0),predicted_contrast=score,raw_predicted_contrast=rawscore,true_contrast=truth[i,j],raw_true_contrast=truth[i,0],local_gain=np.nan,raw_local_gain=rawgain,ref_gap=best[0]-vals[i,0],rpd_record=np.nan)
   if accepted:
    heroes[i]=v[i,j]; q=propose(x,means,heroes,i); qv=cf(q)[0]; info.update(local_gain=qv-vals[i,0],rpd_record=float(qv>best[0])); candidates=[q]+bo(x,y,g,3,[q])
   else: candidates=bo(x,y,g,4,[])
   nv,ny,np_,nt=map(np.stack,zip(*[sample_extended(w,a,seed*100000+1000+len(x)+b) for b,a in enumerate(candidates)])); x=np.vstack((x,candidates)); v=np.concatenate((v,nv)); py=np.concatenate((py,ny)); p=np.concatenate((p,np_)); truth=np.concatenate((truth,nt)); vals=np.vstack((vals,[cf(q) for q in candidates]))
 return rows
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=32); ap.add_argument('--steps',type=int,default=50); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--out',default='rpd_hero_filter.csv'); a=ap.parse_args(); rows=[]
 from functools import partial
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for i,r in enumerate(pool.map(partial(run_filtered,steps=a.steps),range(200,200+a.seeds))):
   rows.extend(r); print('completed',i+1,flush=True); pd.DataFrame(rows).to_csv(a.out,index=False)
