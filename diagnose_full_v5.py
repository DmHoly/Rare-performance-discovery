"""Counterfactual comparison at each split of a shared hybrid history."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from benchmark_hybrid_bo_v5 import CFG, World, D, pools, acquisition

def step(seed,world,hist,rng):
    t=len(hist)-CFG.doe
    cand,hero,gp,x,y,active,rows=pools(hist,rng)
    allc=np.vstack([cand,hero]); mu,sd,ei=acquisition(gp,x,y,allc,'bo_ei')
    ix=[np.argmax(ei[:1280]),1280+np.argmax(ei[1280:2048]),2048+np.argmax(ei[2048:])]
    rec=[]
    for label,i in zip(['retained','replaced_random','hero'],ix):
        rr=allc[i]; true=np.stack([world.sample(rr,seed*100000+70000+j)[1] for j in range(64)])
        rec.append(dict(seed=seed,step=t+1,pool=label,ei=ei[i],mu=mu[i],sd=sd[i],oracle_mean=true.mean(),oracle_median=np.median(true,axis=1).mean(),distance=np.min(np.linalg.norm(x-rr,axis=1)),hero_count=len(rows),complete_heroes=np.isfinite(rows).all(axis=1).sum(),mean_hero_metrics=np.isfinite(rows).sum(axis=1).mean(),active=active))
    chosen=ix[2] if ei[ix[2]]>ei[ix[0]] else ix[0]
    return rec,allc[chosen]

def diagnose(job):
    seed,first_only=job
    world=World(seed,CFG); rng=np.random.default_rng(seed+100000)
    x=rng.uniform(-1,1,(CFG.doe,D)); hist=[world.sample(r,seed*100000+1000+i)[0] for i,r in enumerate(x)]
    rng=np.random.default_rng(seed+200000); out=[]
    for t in range(1 if first_only else CFG.steps):
        rec,r=step(seed,world,hist,rng); out.extend(rec)
        hist.append(world.sample(r,seed*100000+1000+len(hist))[0])
    return out

def main(first_only=False):
    p=argparse.ArgumentParser(); p.add_argument('--start',type=int,default=100); p.add_argument('--stop',type=int,default=120)
    p.add_argument('--out',default='rpd_v5_hybrid_diagnostic.csv' if first_only else 'full_diagnostic_v5.csv')
    args=p.parse_args(); out=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(diagnose,[(s,first_only) for s in range(args.start,args.stop)]):
            out.extend(rows); pd.DataFrame(out).to_csv(args.out,index=False)
    df=pd.DataFrame(out); q=df.pivot(index=['seed','step'],columns='pool')
    bo=np.where(q.ei.retained>=q.ei.replaced_random,q.oracle_mean.retained,q.oracle_mean.replaced_random)
    delta=q.oracle_mean.hero-bo
    print(dict(hero_mean=q.oracle_mean.hero.mean(),bo_mean=bo.mean(),win_rate=(delta>0).mean(),campaigns_positive=(delta.groupby('seed').mean()>0).sum()))

if __name__=='__main__': main()
