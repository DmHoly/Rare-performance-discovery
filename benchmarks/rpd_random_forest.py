"""Paired RPD random forest benchmark; uses rpd_single_hero.py and rpd_hero_filter.py."""
from rpd_hero_filter import *
from sklearn.ensemble import RandomForestRegressor

def propose_rf(x,v,py,i,seed):
 means=np.average(v,axis=1,weights=W); r=x[i]; h=v[i,0]; scale=np.maximum(means.std(0),.15)
 fr=RandomForestRegressor(n_estimators=16,max_depth=7,min_samples_leaf=2,max_features=1.,random_state=seed,n_jobs=1).fit(x,means)
 keep=np.arange(len(x))!=i
 fp=RandomForestRegressor(n_estimators=16,max_depth=7,min_samples_leaf=5,max_features=.8,random_state=seed+1,n_jobs=1).fit(v[keep].reshape(-1,K),py[keep].ravel(),sample_weight=np.tile(W,keep.sum()))
 importance=.25+.75*K*fp.feature_importances_
 angles=np.arange(8)*np.pi/4; offsets=np.concatenate([np.c_[np.cos(angles),np.sin(angles)]*s for s in [.25,.5]])
 pairs=np.repeat(PAIRS,len(offsets),axis=0); c=np.broadcast_to(r,(len(pairs),D)).copy(); c[np.arange(len(c))[:,None],pairs]+=np.tile(offsets,(len(PAIRS),1)); c=np.clip(c,-1,1)
 c=np.unique(c,axis=0); c=c[cdist(c,x).min(1)>1e-7]
 delta=fr.predict(c)-fr.predict(r[None,:])[0]; target=h-means[i]
 score=np.sum(importance*((delta-target)/scale)**2,axis=1)+.15*np.sum((c-r)**2,axis=1)
 j=score.argmin(); q=c[j]; pg=float(fp.predict((means[i]+delta[j])[None,:])[0]-fp.predict(means[i][None,:])[0])
 return q,pg,float(np.sqrt(np.sum(importance*((delta[j]-target)/scale)**2))),float(np.sqrt(np.sum(importance*(target/scale)**2)))

def run_rf(seed,steps=50):
 w=World(seed); initial=np.random.default_rng(seed+100000).uniform(-1,1,(DOE,D)); init=list(zip(*[sample_extended(w,r,seed*100000+1000+i) for i,r in enumerate(initial)])); cache={}; rows=[]
 def cf(r):
  key=r.tobytes()
  if key not in cache: cache[key]=w.confirm(r)
  return cache[key]
 x=initial.copy(); v,py,p,truth=map(np.stack,init); g=np.random.default_rng(seed+200000); vals=np.array([cf(r) for r in x]); info={}
 for t in range(steps+1):
  y=np.median(p,axis=1); best=vals[vals[:,0].argmax()]; rows.append(dict(seed=seed,method='RF_hero_gp',split=t,median=best[0],p98=best[1],**info))
  if t==steps: break
  k=kernel(x,x); L=cho_factor(k+.3*np.eye(len(x)),lower=True,check_finite=False); i=(k@cho_solve(L,y-y.mean(),check_finite=False)).argmax()
  q,pg,dist,dist0=propose_rf(x,v,py,i,seed*100+t); qv=cf(q)[0]
  info=dict(local_gain=qv-vals[i,0],ref_gap=best[0]-vals[i,0],rpd_record=float(qv>best[0]),pred_gain=pg,target_dist=dist,initial_dist=dist0)
  candidates=[q]+bo(x,y,g,3,[q]); nv,ny,np_,nt=map(np.stack,zip(*[sample_extended(w,a,seed*100000+1000+len(x)+b) for b,a in enumerate(candidates)])); x=np.vstack((x,candidates)); v=np.concatenate((v,nv)); py=np.concatenate((py,ny)); p=np.concatenate((p,np_)); truth=np.concatenate((truth,nt)); vals=np.vstack((vals,[cf(q) for q in candidates]))
 return rows
if __name__=='__main__':
 from functools import partial
 ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=32); ap.add_argument('--steps',type=int,default=50); ap.add_argument('--workers',type=int,default=5); ap.add_argument('--out',default='rpd_random_forest.csv'); a=ap.parse_args(); rows=[]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for i,r in enumerate(pool.map(partial(run_rf,steps=a.steps),range(200,200+a.seeds))):
   rows.extend(r); print('completed',i+1,flush=True); pd.DataFrame(rows).to_csv(a.out,index=False)
