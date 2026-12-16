"""Held-out predictive diagnostic, not a new 50-split run."""
from rpd_random_forest import *
from sklearn.linear_model import Ridge
from scipy.stats import spearmanr

def obs(w,r,seed):
 g=np.random.default_rng(seed)
 m=w.nominal(r)+.55*(.65*(w.spatial@g.normal(size=(N,K))@w.mix)+.35*g.normal(size=(N,K)))+.35*g.normal(size=K)
 f=w.perf(m); y=f+.2*g.normal(size=N)+.05*g.normal(size=N); v=m+.15*g.normal(size=(N,K)); order=np.argsort(y)
 ids=np.r_[order[-1],g.choice(order[-5:-1],1,replace=False),g.choice(order[:5],2,replace=False),g.choice(order[5:-5],6,replace=False)]
 return v[ids],y[ids],y,v,f,m

def corr(a,b):
 a=np.ravel(a); b=np.ravel(b); return np.corrcoef(a,b)[0,1] if np.std(a)>1e-12 and np.std(b)>1e-12 else np.nan

def r2(a,b):
 return 1-np.sum((a-b)**2,axis=0)/np.maximum(np.sum((a-a.mean(0))**2,axis=0),1e-12)

class PhysicsGP:
 def __init__(self,x,y,mode):
  self.x=x; self.mode=mode; self.ym=y.mean(0); self.ys=np.maximum(y.std(0),1e-8); z=(y-self.ym)/self.ys
  d=cdist(x,x,'sqeuclidean'); dot=x@x.T/(D/3); best=-np.inf
  for ell in [1.5,3.,6.,12.]:
   a=np.sqrt(5*d)/ell; m=(1+a+a*a/3)*np.exp(-a)
   for noise in [.08,.25,.5,1.]:
    k=m+(dot if mode=='linear_matern' else 0)+noise*np.eye(len(x)); L=cho_factor(k,lower=True,check_finite=False); alpha=cho_solve(L,z,check_finite=False)
    ll=-.5*np.sum(z*alpha)-K*np.log(np.diag(L[0])).sum()
    if ll>best: best=ll; self.ell=ell; self.noise=noise; self.alpha=alpha
 def predict(self,q):
  a=np.sqrt(5*cdist(q,self.x,'sqeuclidean'))/self.ell; k=(1+a+a*a/3)*np.exp(-a)
  if self.mode=='linear_matern': k+=q@self.x.T/(D/3)
  return (k@self.alpha)*self.ys+self.ym

def run_diag(seed):
 w=World(seed); rng=np.random.default_rng(seed+100000); xall=rng.uniform(-1,1,(280,D)); v,py,p,*_=map(np.stack,zip(*[obs(w,r,seed*100000+1000+i) for i,r in enumerate(xall)])); test=rng.uniform(-1,1,(64,D)); _,_,yt,vt,ft,mt=map(np.stack,zip(*[obs(w,r,seed*100000+4000+i) for i,r in enumerate(test)])); nom=w.nominal(test); rows=[]
 for n in [80,280]:
  x=xall[:n]; a=v[:n]; b=py[:n]; means=np.average(a,axis=1,weights=W); y=np.median(p[:n],axis=1)
  k=kernel(x,x); L=cho_factor(k+.3*np.eye(n),lower=True,check_finite=False); i=(k@cho_solve(L,y-y.mean(),check_finite=False)).argmax(); anchor=x[i]; nom0=w.nominal(anchor)
  g=np.random.default_rng(seed+300000); c=np.tile(anchor,(96,1)); pairs=PAIRS[g.choice(len(PAIRS),len(c),replace=False)]; ang=g.uniform(0,2*np.pi,len(c)); rad=g.choice([.25,.5],len(c)); c[np.arange(len(c))[:,None],pairs]+=np.c_[np.cos(ang),np.sin(ang)]*rad[:,None]; c=np.clip(c,-1,1); actual=w.nominal(c)-nom0
  def med_at(q): return np.array([np.median(w.perf(z+w.cm)+w.cy,axis=1).mean() for z in q])
  actualgain=med_at(nom0+actual)-med_at(nom0[None,:])[0]
  rf1=RandomForestRegressor(n_estimators=16,max_depth=7,min_samples_leaf=2,max_features=1.,random_state=seed*100,n_jobs=1).fit(x,means)
  rf2=RandomForestRegressor(n_estimators=16,max_depth=7,min_samples_leaf=5,max_features=.8,random_state=seed*100+1,n_jobs=1).fit(a.reshape(-1,K),b.ravel(),sample_weight=np.tile(W,n))
  mu=x.mean(0); sd=np.maximum(x.std(0),1e-8); lin=Ridge(alpha=10).fit((x-mu)/sd,means)
  deltas={}
  for name,model in [('ridge',lambda z:lin.predict((z-mu)/sd)),('RF',rf1.predict)]+[(mode,PhysicsGP(x,means,mode).predict) for mode in ['matern','linear_matern']]:
   pred=model(test); delta=model(c)-model(anchor[None,:])[0]
   rows.append(dict(seed=seed,n=n,stage='recipe',model=name,r2=float(np.mean(r2(nom,pred))),r2_observed=float(np.mean(r2(mt.mean(1),pred))),corr=corr(actual,delta),rmse=float(np.sqrt(np.mean((actual-delta)**2))),baseline_rmse=float(np.sqrt(np.mean(actual**2))),cos=float(np.mean(np.sum(actual*delta,axis=1)/np.maximum(np.linalg.norm(actual,axis=1)*np.linalg.norm(delta,axis=1),1e-12)))))
   deltas[name]=delta
   if name=='RF': rfdelta=delta
  pred=rf2.predict(vt.reshape(-1,K)).reshape(-1,N); ctr=lambda z:z-z.mean(1,keepdims=True)
  rows.append(dict(seed=seed,n=n,stage='physical',model='RF',r2=float(r2(ft.ravel(),pred.ravel())),r2_observed=float(r2(yt.ravel(),pred.ravel())),corr=corr(ctr(ft),ctr(pred)),observed_corr=corr(ctr(yt),ctr(pred)),rmse=float(np.sqrt(np.mean((ft-pred)**2))),baseline_rmse=float(np.sqrt(np.mean((ft-np.average(b,axis=1,weights=W).mean())**2)))))
  f0=rf2.predict(nom0[None,:])[0]
  for label,est in [('both_RF',rf2.predict(nom0+rfdelta)-f0),('exact_recipe_RF_physical',rf2.predict(nom0+actual)-f0),('RF_recipe_exact_response',med_at(nom0+rfdelta)-med_at(nom0[None,:])[0]),('both_exact',actualgain)]+[(name+'_RF_physical',rf2.predict(nom0+delta)-f0) for name,delta in deltas.items() if name!='RF']+[(name+'_exact_response',med_at(nom0+delta)-med_at(nom0[None,:])[0]) for name,delta in deltas.items() if name!='RF']:
   rows.append(dict(seed=seed,n=n,stage='ablation',model=label,corr=corr(actualgain,est),spearman=spearmanr(actualgain,est).statistic,rmse=float(np.sqrt(np.mean((actualgain-est)**2))),selected_gain=float(actualgain[np.argmax(est)]),max_gain=float(actualgain.max())))
 return rows
if __name__=='__main__':
 rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for i,r in enumerate(pool.map(run_diag,range(200,232))):
   rows.extend(r)
   if (i+1)%4==0: print('completed',i+1,flush=True)
 df=pd.DataFrame(rows); df.to_csv('/mnt/data/rpd_gp_diagnostic.csv',index=False); print(df.groupby(['n','stage','model']).mean(numeric_only=True).round(4).to_string())
