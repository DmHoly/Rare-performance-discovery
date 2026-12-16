"""Independent-wafer physical-response diagnostic, using existing V5 simulator."""
from rpd_gp_diagnostic import *
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.kernel_approximation import Nystroem
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from scipy.optimize import least_squares
import warnings
warnings.filterwarnings('ignore',category=ConvergenceWarning)

def run_response(seed):
 w=World(seed); rng=np.random.default_rng(seed+100000)
 xall=rng.uniform(-1,1,(280,D)); v,py,p,*_=map(np.stack,zip(*[obs(w,r,seed*100000+1000+i) for i,r in enumerate(xall)]))
 test=rng.uniform(-1,1,(64,D)); _,_,yt,vt,ft,mt=map(np.stack,zip(*[obs(w,r,seed*100000+4000+i) for i,r in enumerate(test)])); rows=[]
 for n in [80,280]:
  x=xall[:n]; a=v[:n]; b=py[:n]; means=np.average(a,axis=1,weights=W); y=np.median(p[:n],axis=1)
  k=kernel(x,x); L=cho_factor(k+.3*np.eye(n),lower=True,check_finite=False); i=(k@cho_solve(L,y-y.mean(),check_finite=False)).argmax(); anchor=x[i]; nom0=w.nominal(anchor)
  g=np.random.default_rng(seed+300000); c=np.tile(anchor,(96,1)); pairs=PAIRS[g.choice(len(PAIRS),len(c),replace=False)]; ang=g.uniform(0,2*np.pi,len(c)); rad=g.choice([.25,.5],len(c)); c[np.arange(len(c))[:,None],pairs]+=np.c_[np.cos(ang),np.sin(ang)]*rad[:,None]; c=np.clip(c,-1,1)
  scx=StandardScaler().fit(x); lin=Ridge(alpha=10).fit(scx.transform(x),means); delta=lin.predict(scx.transform(c))-lin.predict(scx.transform(anchor[None,:]))[0]; anchor_est=lin.predict(scx.transform(anchor[None,:]))[0]
  def med_at(q): return np.array([np.median(w.perf(z+w.cm)+w.cy,axis=1).mean() for z in q])
  actual=med_at(w.nominal(c))-med_at(nom0[None,:])[0]
  X=a.reshape(-1,K); Y=b.ravel(); weights=np.tile(W,n); weights=weights/weights.mean(); sc=StandardScaler().fit(X,sample_weight=weights); Z=sc.transform(X)
  rf=RandomForestRegressor(n_estimators=16,max_depth=7,min_samples_leaf=5,max_features=.8,random_state=seed*100+1,n_jobs=1).fit(X,Y,sample_weight=weights)
  poly=PolynomialFeatures(2,include_bias=False).fit(Z); phi=poly.transform(Z); quad=Ridge(alpha=20).fit(phi,Y,sample_weight=weights)
  phiw=phi.reshape(n,10,-1); phic=phiw-np.average(phiw,axis=1,weights=W)[:,None,:]; yc=b-np.average(b,axis=1,weights=W)[:,None]; qctr=Ridge(alpha=20,fit_intercept=False).fit(phic.reshape(n*10,-1),yc.ravel(),sample_weight=weights); offset=np.average(Y-qctr.predict(phi),weights=weights)
  ny=Nystroem(kernel='rbf',gamma=.05,n_components=128,random_state=seed).fit(Z); gp=Ridge(alpha=3).fit(ny.transform(Z),Y,sample_weight=weights)
  mlp=MLPRegressor(hidden_layer_sizes=(32,16),activation='tanh',alpha=2.,learning_rate_init=.003,max_iter=100,random_state=seed,batch_size=128).fit(Z,Y,sample_weight=weights)
  # Simulator-informed response family: known functional form, no true parameters.
  def response(q,theta):
   d=q-theta[:K]; return 1/(1+(d*d)@np.exp(theta[K:2*K])+np.exp(theta[-1])*(d[:,0]+d[:,1])**2)
  fit=least_squares(lambda th: np.sqrt(weights)*(response(X,th)-Y),np.r_[np.zeros(K),np.full(K,-2.5),-2.5],bounds=(np.r_[np.full(K,-2.),np.full(K+1,-9.)],np.r_[np.full(K,2.),np.full(K+1,1.)]),max_nfev=40)
  models={'RF':rf.predict,'quadratic':lambda q:quad.predict(poly.transform(sc.transform(q))), 'quadratic_contrasts':lambda q:qctr.predict(poly.transform(sc.transform(q)))+offset,'GP_approx':lambda q:gp.predict(ny.transform(sc.transform(q))), 'MLP':lambda q:mlp.predict(sc.transform(q)), 'physics_informed':lambda q:response(q,fit.x)}
  for name,fn in models.items():
   pred=fn(vt.reshape(-1,K)).reshape(-1,N); ctr=lambda z:z-z.mean(1,keepdims=True)
   gain=fn(nom0+delta)-fn(nom0[None,:])[0]; gain_est=fn(anchor_est+delta)-fn(anchor_est[None,:])[0]
   rows.append(dict(seed=seed,n=n,model=name,r2_true=float(r2(ft.ravel(),pred.ravel())),r2_measured=float(r2(yt.ravel(),pred.ravel())),corr_intra=corr(ctr(ft),ctr(pred)),corr_gain=corr(actual,gain),corr_gain_est=corr(actual,gain_est),spearman_est=spearmanr(actual,gain_est).statistic,selected_gain=float(actual[np.argmax(gain_est)]),max_gain=float(actual.max()),selected_improves=float(actual[np.argmax(gain_est)]>0)))
  gain=med_at(nom0+delta)-med_at(nom0[None,:])[0]
  rows.append(dict(seed=seed,n=n,model='oracle_response',corr_gain=corr(actual,gain),selected_gain=float(actual[np.argmax(gain)]),max_gain=float(actual.max()),selected_improves=float(actual[np.argmax(gain)]>0)))
 return rows
if __name__=='__main__':
 rows=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  for i,r in enumerate(pool.map(run_response,range(200,232))):
   rows.extend(r); pd.DataFrame(rows).to_csv('/mnt/data/rpd_response_diagnostic.csv',index=False)
   if (i+1)%4==0: print('completed',i+1,flush=True)
 print(pd.DataFrame(rows).groupby(['n','model']).mean(numeric_only=True).round(4).to_string())
