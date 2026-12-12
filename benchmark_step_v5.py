"""Matched step-size sensitivity on V5 sparse metrology; oracle only evaluates."""
import argparse
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from synthetic_rpd_v5 import World, Config, D, K, N
from run_extended_v5 import propose
CFG=Config(doe=32,steps=24,replicates=24,degree=1)
VARIANTS={'rpd_025':('rpd',.25),'rpd_05':('rpd',.5),'rpd_1':('rpd',1.),'rpd_2':('rpd',2.),'rpd_adaptive':('rpd',None),'direct_05':('direct',.5),'direct_1':('direct',1.),'direct_2':('direct',2.),'direct_adaptive':('direct',None)}
def run(seed):
    w=World(seed,CFG); rng=np.random.default_rng(seed+100000)
    initial=[w.sample(r,seed*100000+1000+i)[0] for i,r in enumerate(rng.uniform(-1,1,(CFG.doe,D)))]
    def draws(offset,count):
        noise=[]; eps=[]
        for j in range(count):
            q=np.random.default_rng(seed*100000+offset+j)
            local=.65*(w.spatial@q.normal(size=(N,K))@w.mix)+.35*q.normal(size=(N,K))
            noise.append(CFG.wafer_noise*q.normal(size=K)+CFG.local_noise*local)
            eps.append(CFG.performance_noise*q.normal(size=N))
        return np.array(noise),np.array(eps)
    a,b=draws(80000,256); c,d=draws(50000,CFG.replicates)
    def evaluate(r,noise,eps):
        return w.perf((w.nominal(r)+noise).reshape(-1,K)).reshape(-1,N)+eps
    def oracle(r): return evaluate(r,a,b).mean()
    base_vals=[oracle(o.recipe) for o in initial]; out=[]
    for name,(method,fixed) in VARIANTS.items():
        hist=initial.copy(); vals=base_vals.copy(); rng=np.random.default_rng(seed+200000)
        step=1. if fixed is None else fixed; med=[np.median(o.performance) for o in hist]
        for t in range(CFG.steps+1):
            i=int(np.argmax(med)); r=hist[i].recipe; confirm=evaluate(r,c,d)
            out.append(dict(seed=seed,method=name,wafers=len(hist),step=step,confirmed_mean=confirm.mean(),confirmed_median=np.median(confirm,axis=1).mean(),confirmed_hero=np.quantile(confirm,.98,axis=1).mean(),selected=vals[i],oracle_best=max(vals),selection_loss=max(vals)-vals[i],last=vals[-1]))
            if t==CFG.steps: break
            r=propose(hist,method,replace(CFG,step_size=step),rng)
            o=w.sample(r,seed*100000+1000+len(hist))[0]; new=float(np.median(o.performance)); improved=new>max(med)
            hist.append(o); vals.append(oracle(r)); med.append(new)
            if fixed is None: step=float(np.clip(step*(1.5 if improved else .8),.25,2.))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--start',type=int,default=100);p.add_argument('--stop',type=int,default=120);p.add_argument('--out',default='step_v5.csv');p.add_argument('--workers',type=int,default=4);args=p.parse_args(); rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for seed,res in zip(range(args.start,args.stop),pool.map(run,range(args.start,args.stop))):
            rows.extend(res);pd.DataFrame(rows).to_csv(args.out,index=False);print(seed,flush=True)
    df=pd.DataFrame(rows); print(df[df.wafers==56].groupby('method')[['confirmed_mean','oracle_best','selected','last']].mean())
