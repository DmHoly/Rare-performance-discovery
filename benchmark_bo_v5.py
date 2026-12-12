"""Add GP-UCB and GP-EI to the frozen extended V5 benchmark."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import warnings
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.exceptions import ConvergenceWarning
from synthetic_rpd_v5 import Config, World, D
CFG=Config(doe=32,steps=24,replicates=24,degree=1)
METHODS=('bo_ucb','bo_ei')
def propose(history,method,rng):
    x=np.stack([o.recipe for o in history]); y=np.array([np.median(o.performance) for o in history])
    kernel=ConstantKernel(1.,(.05,20.))*Matern(length_scale=3.,length_scale_bounds=(.3,30.),nu=2.5)+WhiteKernel(.3,(.001,2.))
    gp=GaussianProcessRegressor(kernel=kernel,normalize_y=True,alpha=1e-8,random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning); gp.fit(x,y)
    leaders=x[np.argsort(y)[-5:]]; centers=leaders[rng.integers(len(leaders),size=1536)]
    directions=rng.normal(size=centers.shape); directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    radii=rng.choice([.25,.5,1.,2.],size=(len(centers),1))
    cand=np.vstack([rng.uniform(-1,1,(512,D)),np.clip(centers+radii*directions,-1,1)])
    mu,sd=gp.predict(cand,return_std=True)
    noise=gp.kernel_.k2.noise_level*np.std(y)**2; sd=np.sqrt(np.maximum(sd**2-noise,1e-12))
    if method=='bo_ucb': score=mu+1.5*sd
    else:
        best=gp.predict(x).max(); improvement=mu-best; z=improvement/sd
        score=improvement*ndtr(z)+sd*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    return cand[np.argmax(score)]
def run(seed):
    cfg=CFG; world=World(seed,cfg); rng=np.random.default_rng(seed+100000)
    doe=rng.uniform(-1,1,(cfg.doe,D)); initial=[world.sample(r,seed*100000+1000+i)[0] for i,r in enumerate(doe)]
    rows=[]
    for method in METHODS:
        history=initial.copy(); opt_rng=np.random.default_rng(seed+200000)
        for t in range(cfg.steps+1):
            medians=np.array([np.median(o.performance) for o in history]); incumbent=history[int(np.argmax(medians))].recipe
            confirm=np.stack([world.sample(incumbent,seed*100000+50000+j)[1] for j in range(cfg.replicates)])
            row=dict(seed=seed,method=method,wafers=len(history),observed_best_median=medians.max(),observed_best_hero=max(np.quantile(o.performance,.98) for o in history),confirmed_mean=confirm.mean(),confirmed_median=np.median(confirm,axis=1).mean(),confirmed_hero=np.quantile(confirm,.98,axis=1).mean())
            rows.extend(dict(scenario=s,**row) for s in ('sparse','dense'))
            if t<cfg.steps:
                r=propose(history,method,opt_rng); history.append(world.sample(r,seed*100000+1000+len(history))[0])
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='results_v5_bo.csv'); p.add_argument('--start',type=int,default=100); p.add_argument('--stop',type=int,default=120); args=p.parse_args()
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed,result in zip(range(args.start,args.stop),pool.map(run,range(args.start,args.stop))):
            rows.extend(result); print('completed',seed,flush=True)
    df=pd.DataFrame(rows); assert np.isfinite(df.select_dtypes('number')).all().all(); df.to_csv(args.out,index=False)
    print(df[df.wafers==56].groupby(['scenario','method']).confirmed_mean.agg(['mean','count']))
