"""Matched EI with RPD-oriented candidate generation; sparse metrology."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import warnings
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.exceptions import ConvergenceWarning
from synthetic_rpd_v5 import Config, World, D, K, regression
CFG=Config(doe=32,steps=24,replicates=24,degree=1)
METHODS=('rpd_bo_ei',)
def pools(history,rng):
    x=np.stack([o.recipe for o in history]); y=np.array([np.median(o.performance) for o in history])
    kernel=ConstantKernel(1.,(.05,20.))*Matern(length_scale=3.,length_scale_bounds=(.3,30.),nu=2.5)+WhiteKernel(.3,(.001,2.))
    gp=GaussianProcessRegressor(kernel=kernel,normalize_y=True,alpha=1e-8,random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning); gp.fit(x,y)
    leaders=x[np.argsort(y)[-5:]]; centers=leaders[rng.integers(len(leaders),size=1536)]
    directions=rng.normal(size=centers.shape); directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    radii=rng.choice([.25,.5,1.,2.],size=(len(centers),1))
    cand=np.vstack([rng.uniform(-1,1,(512,D)),np.clip(centers+radii*directions,-1,1)])
    r=x[np.argmax(y)]
    metrics=np.stack([o.metrics for o in history]); perf=np.stack([o.performance for o in history])
    means=np.nanmean(metrics,axis=1); g=regression(x,means,CFG.degree)
    filled=np.where(np.isfinite(metrics),metrics,means[:,None,:]); f=regression(filled.reshape(-1,K),perf.ravel(),CFG.degree)
    rows=metrics[perf>=np.quantile(perf,.95)]; counts=np.isfinite(rows).sum(axis=0); supported=counts>=3
    target=np.divide(np.nansum(rows,axis=0),counts,out=np.zeros(K),where=counts>0)
    center=g.predict(r[None])[0]; target=np.where(supported,target,center); scale=np.maximum(np.nanstd(metrics,axis=(0,1)),.1)
    e=1e-4*np.eye(K); sensitivity=np.abs((f.predict(center+e)-f.predict(center-e))/(2e-4))*scale
    weight=supported*sensitivity*counts/(counts+5); active=False
    hero=cand[-768:].copy()
    if weight.sum()>1e-10:
        weight/=weight.sum()
        def objective(z): return -np.sum(weight*((g.predict(z)-target)/scale)**2,axis=1)
        delta=1e-4*np.eye(D); a=np.clip(r+delta,-1,1); b=np.clip(r-delta,-1,1)
        grad=(objective(a)-objective(b))/np.maximum(np.linalg.norm(a-b,axis=1),1e-12)
        norm=np.linalg.norm(grad)
        if norm>1e-10:
            d=grad/norm; guided=d+.5*directions[-768:]; guided/=np.linalg.norm(guided,axis=1,keepdims=True)
            hero=np.clip(centers[-768:]+radii[-768:]*guided,-1,1)
            hero[-4:]=np.clip(r+np.array([.25,.5,1.,2.])[:,None]*d,-1,1)
            active=True
    return cand,hero,gp,x,y,active,rows
def acquisition(gp,x,y,cand,method):
    mu,sd=gp.predict(cand,return_std=True)
    noise=gp.kernel_.k2.noise_level*np.std(y)**2; sd=np.sqrt(np.maximum(sd**2-noise,1e-12))
    if method=='bo_ucb': score=mu+1.5*sd
    else:
        best=gp.predict(x).max(); improvement=mu-best; z=improvement/sd
        score=improvement*ndtr(z)+sd*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    return mu,sd,score
def propose(history,method,rng):
    cand,hero,gp,x,y,active,rows=pools(history,rng)
    if active: cand[-768:]=hero
    mu,sd,score=acquisition(gp,x,y,cand,method)
    i=np.argmax(score); return cand[i], int(active and i>=1280)
def run(seed):
    cfg=CFG; world=World(seed,cfg); rng=np.random.default_rng(seed+100000)
    doe=rng.uniform(-1,1,(cfg.doe,D)); initial=[world.sample(r,seed*100000+1000+i)[0] for i,r in enumerate(doe)]
    rows=[]
    for method in METHODS:
        history=initial.copy(); opt_rng=np.random.default_rng(seed+200000); guided_count=0
        for t in range(cfg.steps+1):
            medians=np.array([np.median(o.performance) for o in history]); incumbent=history[int(np.argmax(medians))].recipe
            confirm=np.stack([world.sample(incumbent,seed*100000+50000+j)[1] for j in range(cfg.replicates)])
            row=dict(seed=seed,method=method,wafers=len(history),observed_best_median=medians.max(),observed_best_hero=max(np.quantile(o.performance,.98) for o in history),confirmed_mean=confirm.mean(),confirmed_median=np.median(confirm,axis=1).mean(),confirmed_hero=np.quantile(confirm,.98,axis=1).mean())
            rows.append(dict(scenario='sparse',guided_count=guided_count,**row))
            if t<cfg.steps:
                r,guided=propose(history,method,opt_rng); guided_count+=guided; history.append(world.sample(r,seed*100000+1000+len(history))[0])
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='hybrid_bo_v5_results.csv'); p.add_argument('--start',type=int,default=100); p.add_argument('--stop',type=int,default=120); args=p.parse_args()
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed,result in zip(range(args.start,args.stop),pool.map(run,range(args.start,args.stop))):
            rows.extend(result); pd.DataFrame(rows).to_csv(args.out,index=False); print('completed',seed,flush=True)
    df=pd.DataFrame(rows); assert np.isfinite(df.select_dtypes('number')).all().all(); df.to_csv(args.out,index=False)
    print(df[df.wafers==56].groupby(['scenario','method']).confirmed_mean.agg(['mean','count']))
