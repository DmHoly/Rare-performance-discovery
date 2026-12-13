"""V5 long-horizon reference-selection diagnostic.
Run: python benchmarks/rpd_reference.py --seeds 32 --out reference_results.csv
Dependencies: numpy, scipy, pandas. Historical seeds 200..231.
Oracle is a privileged diagnostic, never a deployable optimizer.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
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
TRI=np.triu_indices(K)

class World:
    def __init__(self,seed):
        g=np.random.default_rng(seed)
        self.a=g.normal(size=(D,K))/np.sqrt(D)
        self.b=g.normal(size=(D,K))/np.sqrt(D)
        self.a[:,5:]*=.8; self.b[:,5:]*=.8
        self.target=g.uniform(-.8,.8,K)
        self.weights=g.uniform(.5,1.5,K); self.weights[3:5]=0
        xy=np.array([(x,y) for x in np.linspace(-1,1,10) for y in np.linspace(-1,1,5)])
        self.spatial=np.linalg.cholesky(np.exp(-cdist(xy,xy,'sqeuclidean')/.35)+1e-6*np.eye(N))
        self.mix=g.normal(size=(K,K))/np.sqrt(K)
        self.bank(seed*100000+50000)
    def bank(self,seed):
        g=np.random.default_rng(seed)
        self.cm=.35*g.normal(size=(CONF,1,K))+.55*(.65*(self.spatial@g.normal(size=(CONF,N,K))@self.mix)+.35*g.normal(size=(CONF,N,K)))
        self.cy=.2*g.normal(size=(CONF,N))
    def nominal(self,r):
        return r@self.a+.5*np.sin(2*r@self.b)
    def perf(self,m):
        z=m-self.target
        return 1/(1+(z*z)@self.weights/self.weights.sum()+.125*(z[...,0]+z[...,1])**2)
    def confirm(self,r):
        y=self.perf(self.nominal(r)+self.cm)+self.cy
        return np.array([np.median(y,axis=1).mean(),np.quantile(y,.98,axis=1).mean()])

def sample(w,r,seed,design='targeted'):
    g=np.random.default_rng(seed)
    m=w.nominal(r)+.55*(.65*(w.spatial@g.normal(size=(N,K))@w.mix)+.35*g.normal(size=(N,K)))+.35*g.normal(size=K)
    y=w.perf(m)+.2*g.normal(size=N)+.05*g.normal(size=N)
    v=m+.15*g.normal(size=(N,K)); mask=np.zeros((N,K),bool); weight=np.ones(N)
    if design=='independent':
        for k in range(K): mask[g.choice(N,10,replace=False),k]=True
    elif design=='colocated':
        ids=g.choice(N,10,replace=False); mask[ids]=True; weight[:]=0; weight[ids]=5
    else:
        order=np.argsort(y); weight[:]=0
        for group,n in [(order[:5],2),(order[5:-5],6),(order[-5:],2)]:
            ids=g.choice(group,n,replace=False); mask[ids]=True; weight[ids]=len(group)/n
    return np.where(mask,v,np.nan),y,weight

def ridge(x,y):
    mu=x.mean(0); sd=np.maximum(x.std(0),1e-8); z=(x-mu)/sd; ym=y.mean(0)
    b=np.linalg.solve(z.T@z+10*np.eye(x.shape[1]),z.T@(y-ym))/sd.reshape((-1,)+(1,)*(y.ndim-1))
    return ym-mu@b,b

def features(z):
    return np.concatenate([z,z[...,TRI[0]]*z[...,TRI[1]]],axis=-1)

def propose(x,m,p,weights,r,design='targeted'):
    if design=='independent':
        means=np.nanmean(m,1); filled=np.where(np.isfinite(m),m,means[:,None,:]); ww=np.ones_like(p)
    else:
        idx=np.argsort(weights,axis=1)[:,-10:]
        ww=np.take_along_axis(weights,idx,1)
        filled=np.take_along_axis(m,idx[:,:,None],1); p=np.take_along_axis(p,idx,1)
        means=np.einsum('wn,wnk->wk',ww,filled)/ww.sum(1)[:,None]
    a,b=ridge(x,means); center=a+r@b
    scale=np.maximum(np.sqrt(np.sum(ww[:,:,None]*(filled-means[:,None,:])**2,axis=(0,1))/ww.sum()),.15)
    scale=np.maximum(scale,np.std(means,axis=0)*.5)
    phi=features((filled-center)/scale); sw=ww.sum(1)
    phi=phi-np.einsum('wn,wnf->wf',ww,phi)[:,None,:]/sw[:,None,None]
    dy=p-np.sum(ww*p,1)[:,None]/sw[:,None]
    distance=np.mean((a+x@b-center)**2,axis=1)
    local=np.exp(-distance/(2*.85**2)); q=np.sqrt(ww*local[:,None])
    A=(phi*q[:,:,None]).reshape(-1,phi.shape[-1]); Y=(dy*q).ravel()
    coef=np.linalg.solve(A.T@A+np.diag(np.r_[np.full(K,10.),np.full(len(TRI[0]),30.)]),A.T@Y)
    grad=b@(coef[:K]/scale)
    dirs=np.zeros((len(PAIRS),D)); dirs[np.arange(len(PAIRS))[:,None],PAIRS]=grad[PAIRS]
    dirs/=np.maximum(np.linalg.norm(dirs,axis=1,keepdims=True),1e-12)
    c=np.clip(r+.5*dirs,-1,1)
    score=features((a+c@b-center)/scale)@coef
    score[cdist(c,x).min(1)<1e-7]=-np.inf
    return c[score.argmax()],grad

def kernel(x,y):
    d=np.sqrt(5)*cdist(x,y)/3.
    return (1+d+d*d/3)*np.exp(-d)

def bo(x,y,g,n,reserved):
    base=x[np.argsort(y)[-5:]]; size=384
    c=base[g.integers(len(base),size=size)].copy()
    i=g.integers(D,size=size); j=(i+g.integers(1,D,size=size))%D
    rad=g.choice([.25,.5,1.,2.],size=size); ang=g.uniform(0,2*np.pi,size)
    c[np.arange(size),i]+=rad*np.cos(ang); c[np.arange(size),j]+=rad*np.sin(ang)
    c=np.unique(np.clip(c,-1,1),axis=0); c=c[cdist(c,x).min(1)>1e-7]
    k=kernel(x,x); L=cho_factor(k+.3*np.eye(len(x)),lower=True,check_finite=False)
    alpha=cho_solve(L,(y-y.mean())/max(y.std(),1e-6),check_finite=False)
    cross=kernel(x,c); v=solve_triangular(L[0],cross,lower=True,check_finite=False)
    mu=cross.T@alpha; var=np.maximum(1-(v*v).sum(0),1e-8); best=(k@alpha).max(); out=[]
    for _ in range(n):
        pp=np.array(reserved+out)
        if len(pp):
            vp=solve_triangular(L[0],kernel(x,pp),lower=True,check_finite=False)
            cp=kernel(c,pp)-v.T@vp
            vv=kernel(pp,pp)-vp.T@vp+.3*np.eye(len(pp))
            var2=np.maximum(var-np.sum(cp*np.linalg.solve(vv,cp.T).T,1),1e-8)
        else:
            var2=var
        sd=np.sqrt(var2); z=(mu-best)/sd
        ei=(mu-best)*ndtr(z)+sd*np.exp(-z*z/2)/np.sqrt(2*np.pi)
        for q in reserved+out: ei[np.linalg.norm(c-q,axis=1)<.15]=-np.inf
        out.append(c[np.argmax(ei)])
    return out

def run(seed):
    w=World(seed); oracle=World(seed); oracle.bank(seed*100000+60000)
    initial=np.random.default_rng(seed+100000).uniform(-1,1,(DOE,D))
    records=[]; caches=[{},{}]
    def cf(r,bank=0):
        key=r.tobytes(); cache=caches[bank]
        if key not in cache: cache[key]=(w if bank==0 else oracle).confirm(r)
        return cache[key]
    design='targeted'
    init=list(zip(*[sample(w,r,seed*100000+1000+i,design) for i,r in enumerate(initial)]))
    for method in ['BO','global','oracle']:
        x=initial.copy(); m,p,ww=map(np.stack,init); g=np.random.default_rng(seed+200000)
        archive=None; hero_record=None; gain=gap=beat=hit=np.nan
        for t in range(STEPS+1):
            y=np.median(p,axis=1)
            k=kernel(x,x); L=cho_factor(k+.3*np.eye(len(x)),lower=True,check_finite=False)
            mu=k@cho_solve(L,y-y.mean(),check_finite=False)+y.mean()
            r=x[np.argmax([cf(q,1)[0] for q in x])] if method=='oracle' else x[mu.argmax()]
            vals=np.array([cf(q) for q in (x[-4:] if t else x)])
            new=vals[vals[:,0].argmax()]; record=bool(t and new[0]>archive[0])
            archive=new.copy() if t==0 or record else archive
            hero_record=vals[:,1].max() if t==0 else max(hero_record,vals[:,1].max())
            med,hero=cf(r)
            records.append(dict(seed=seed,method=method,split=t,archive_median=archive[0],
                archive_hero=archive[1],hero_record=hero_record,median=med,hero=hero,
                record_median=record,rpd_gain=gain,ref_gap=gap,rpd_record=beat,
                ref_hit=hit,current_gap=archive[0]-med))
            if t==STEPS: break
            if method=='BO':
                candidates=bo(x,y,g,4,[])
            else:
                q,grad=propose(x,m,p,ww,r,design)
                gain=cf(q)[0]-med; gap=archive[0]-med
                beat=float(cf(q)[0]>archive[0]+1e-10); hit=float(gap<1e-10)
                candidates=[q]+bo(x,y,g,3,[q])
            assert len(candidates)==4
            samples=[sample(w,v,seed*100000+1000+len(x)+i,design) for i,v in enumerate(candidates)]
            nm,np_,nw=map(np.stack,zip(*samples))
            x=np.vstack((x,candidates)); m=np.concatenate((m,nm))
            p=np.concatenate((p,np_)); ww=np.concatenate((ww,nw))
    return records

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,default=32)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--out',default='reference_results.csv')
    args=parser.parse_args(); rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,res in enumerate(pool.map(run,range(200,200+args.seeds))):
            rows.extend(res); print('completed',i+1,flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==args.seeds*3*(STEPS+1)
    df.to_csv(args.out,index=False)
    print(df.groupby(['method','split'])[['archive_median','archive_hero']].mean().loc[(slice(None),[0,5,10,20,50]),:])

if __name__=='__main__':
    main()
