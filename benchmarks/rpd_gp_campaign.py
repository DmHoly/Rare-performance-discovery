"""RPD campaign: linear recipe mapping, Nyström RBF response, hero-directed candidates."""
from rpd_hero_filter import *
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from functools import partial

def run_campaign(seed,steps=50):
 w=World(seed); initial=np.random.default_rng(seed+100000).uniform(-1,1,(DOE,D)); init=list(zip(*[sample_extended(w,r,seed*100000+1000+i) for i,r in enumerate(initial)])); rows=[]
 x=initial.copy(); v,py,p,truth=map(np.stack,init); g=np.random.default_rng(seed+200000); vals=np.array([w.confirm(r) for r in x]); info={}
 for t in range(steps+1):
  y=np.median(p,axis=1); best=vals[vals[:,0].argmax()]; rows.append(dict(seed=seed,method='hero_GP_response',split=t,median=best[0],p98=best[1],**info))
  if t==steps: break
  k=kernel(x,x); L=cho_factor(k+.3*np.eye(len(x)),lower=True,check_finite=False); i=(k@cho_solve(L,y-y.mean(),check_finite=False)).argmax(); r=x[i]
  means=np.average(v,axis=1,weights=W); sx=StandardScaler().fit(x); lm=Ridge(alpha=10).fit(sx.transform(x),means); b=lm.coef_.T/sx.scale_[:,None]; center=lm.predict(sx.transform(r[None,:]))[0]; scale=np.maximum(means.std(0),.15); B=b/scale; target=(v[i,0]-means[i])/scale
  A=B[PAIRS]; gram=A@A.transpose(0,2,1)+.15*np.eye(2); rhs=A@target; steps2=np.linalg.solve(gram,rhs[...,None])[...,0]; steps2*=np.minimum(1,.5/np.maximum(np.linalg.norm(steps2,axis=1),1e-12))[:,None]
  c=np.broadcast_to(r,(len(PAIRS),D)).copy(); c[np.arange(len(c))[:,None],PAIRS]+=steps2; c=np.clip(c,-1,1); c=c[cdist(c,x).min(1)>1e-7]
  mask=np.arange(len(x))!=i; X=v[mask].reshape(-1,K); Y=py[mask].ravel(); weights=np.tile(W,mask.sum()); weights=weights/weights.mean(); sc=StandardScaler().fit(X,sample_weight=weights); Z=sc.transform(X)
  ny=Nystroem(kernel='rbf',gamma=.05,n_components=128,random_state=seed).fit(Z); gp=Ridge(alpha=3).fit(ny.transform(Z),Y,sample_weight=weights)
  pred=lambda q:gp.predict(ny.transform(sc.transform(q)))
  delta=(c-r)@b; pg=pred(center+delta)-pred(center[None,:])[0]; j=pg.argmax(); q=c[j]; qv=w.confirm(q)[0]; info=dict(local_gain=qv-vals[i,0],ref_gap=best[0]-vals[i,0],rpd_record=float(qv>best[0]),pred_gain=float(pg[j]),target_dist=float(np.linalg.norm((delta[j]/scale)-target)),initial_dist=float(np.linalg.norm(target)))
  candidates=[q]+bo(x,y,g,3,[q]); nv,ny_,np_,nt=map(np.stack,zip(*[sample_extended(w,a,seed*100000+1000+len(x)+j) for j,a in enumerate(candidates)])); x=np.vstack((x,candidates)); v=np.concatenate((v,nv)); py=np.concatenate((py,ny_)); p=np.concatenate((p,np_)); truth=np.concatenate((truth,nt)); vals=np.vstack((vals,[w.confirm(a) for a in candidates]))
 return rows
if __name__=='__main__':
 ap=argparse.ArgumentParser(); ap.add_argument('--start',type=int,default=200); ap.add_argument('--seeds',type=int,default=32); ap.add_argument('--steps',type=int,default=50); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--out',default='/mnt/data/rpd_gp_campaign.csv'); a=ap.parse_args(); rows=[]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for i,res in enumerate(pool.map(partial(run_campaign,steps=a.steps),range(a.start,a.start+a.seeds))):
   rows.extend(res); pd.DataFrame(rows).to_csv(a.out,index=False); print('completed',i+1,flush=True)
