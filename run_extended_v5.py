from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import synthetic_rpd_v5 as v
from synthetic_rpd_v5 import Config, campaign, self_test
BASE=Config(doe=32,steps=24,replicates=24,degree=1)
SCENARIOS={'sparse':BASE,'dense':replace(BASE,points=50),'weak_control':replace(BASE,control=0.),'high_noise':replace(BASE,performance_noise=.5),'linear':replace(BASE,nonlinearity=0.)}
OUT=Path(__file__).parent/'results_v5_extended'

def propose(history, method, cfg, rng):
    x=np.stack([o.recipe for o in history]); y=np.array([np.median(o.performance) for o in history]); r=x[np.argmax(y)].copy()
    direct=v.regression(x,y,cfg.degree); objective=lambda z:direct.predict(z)
    if method!='direct':
        metrics=np.stack([o.metrics for o in history]); perf=np.stack([o.performance for o in history]); means=np.nanmean(metrics,axis=1)
        g=v.regression(x,means,cfg.degree); filled=np.where(np.isfinite(metrics),metrics,means[:,None,:]); f=v.regression(filled.reshape(-1,v.K),perf.ravel(),cfg.degree)
        objective=lambda z:f.predict(g.predict(z))
        if method=='rpd':
            rows=metrics[perf>=np.quantile(perf,.95)]; counts=np.isfinite(rows).sum(axis=0); supported=counts>=3
            target=np.divide(np.nansum(rows,axis=0),counts,out=np.zeros(v.K),where=counts>0)
            center=g.predict(r[None])[0]; target=np.where(supported,target,center); scale=np.maximum(np.nanstd(metrics,axis=(0,1)),.1)
            e=1e-4*np.eye(v.K); sensitivity=np.abs((f.predict(center+e)-f.predict(center-e))/(2e-4))*scale
            weight=supported*sensitivity*counts/(counts+5)
            if weight.sum()>1e-10:
                weight/=weight.sum(); objective=lambda z:-np.sum(weight*((g.predict(z)-target)/scale)**2,axis=1)
    delta=1e-4*np.eye(v.D); a=np.clip(r+delta,-1,1); b=np.clip(r-delta,-1,1)
    grad=(objective(a)-objective(b))/np.maximum(np.linalg.norm(a-b,axis=1),1e-12); norm=np.linalg.norm(grad)
    if norm<1e-10: grad=rng.normal(size=v.D); norm=np.linalg.norm(grad)
    candidate=np.clip(r+cfg.step_size*grad/norm,-1,1)
    if np.min(np.linalg.norm(x-candidate,axis=1))<1e-6:
        direction=rng.normal(size=v.D); candidate=np.clip(r+cfg.step_size*direction/np.linalg.norm(direction),-1,1)
    return candidate

def run(job):
    name,seed=job
    v.propose=propose
    return [dict(scenario=name,**r) for r in campaign(seed,SCENARIOS[name])]

def main():
    OUT.mkdir(exist_ok=True)
    a,b=map(int,sys.argv[1:3]); names=sys.argv[3:] or list(SCENARIOS)
    jobs=[(name,seed) for seed in range(a,b) for name in names]
    records=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(run,jobs,chunksize=1): records.extend(rows)
    df=pd.DataFrame(records); df.to_csv(OUT/f'part_{a}_{b}_{names[0]}.csv',index=False)
    print(df[df.wafers==df.wafers.max()].groupby(['scenario','method']).confirmed_mean.agg(['mean','count']))
if __name__=='__main__': main()
