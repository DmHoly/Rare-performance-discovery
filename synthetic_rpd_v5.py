"""Synthetic RPD benchmark: recipe -> physical metrics -> performance -> observation.
Run: python synthetic_rpd_v5.py --seeds 10 --out results_v5
Requires numpy, pandas, matplotlib, scikit-learn. No LED model or oracle in optimizer.
"""
import argparse
from pathlib import Path
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

METHODS = ('direct', 'mediated', 'rpd')
D, K, N = 24, 10, 50

@dataclass(frozen=True)
class Config:
    nonlinearity: float = .5
    control: float = .8
    wafer_noise: float = .35
    local_noise: float = .55
    measurement_noise: float = .15
    performance_noise: float = .2
    performance_measurement_noise: float = .05
    points: int = 10
    doe: int = 32
    steps: int = 16
    replicates: int = 12
    step_size: float = .25
    degree: int = 2

@dataclass(frozen=True)
class Observation:
    recipe: np.ndarray
    metrics: np.ndarray  # NaN = not measured
    performance: np.ndarray

class World:
    def __init__(self, seed, cfg):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        self.a = rng.normal(size=(D, K)) / np.sqrt(D)
        self.b = rng.normal(size=(D, K)) / np.sqrt(D)
        # Some performance-relevant channels cannot be changed by recipe.
        self.a[:, 5:] *= cfg.control
        self.b[:, 5:] *= cfg.control
        self.target = rng.uniform(-.8, .8, K)
        self.weights = rng.uniform(.5, 1.5, K)
        self.weights[3:5] = 0.  # nuisance metrics
        self.xy = np.array([(x, y) for x in np.linspace(-1, 1, 10)
                           for y in np.linspace(-1, 1, 5)])
        dist = ((self.xy[:, None] - self.xy[None, :])**2).sum(axis=2)
        self.spatial = np.linalg.cholesky(np.exp(-dist/.35) + 1e-6*np.eye(N))
        # Shared latent local variation, plus independent channel variation.
        self.mix = rng.normal(size=(K, K))/np.sqrt(K)

    def nominal(self, r):
        return r @ self.a + self.cfg.nonlinearity * np.sin(2*r @ self.b)

    def perf(self, m):
        z = m - self.target
        # Smooth bounded optimum; interactions are tunable, no planted hero label.
        loss = (z*z) @ self.weights / self.weights.sum()
        loss += self.cfg.nonlinearity * .25*(z[:, 0]+z[:, 1])**2
        return 1/(1+loss)

    def sample(self, r, seed):
        c = self.cfg
        rng = np.random.default_rng(seed)
        local = .65*(self.spatial @ rng.normal(size=(N,K)) @ self.mix) + .35*rng.normal(size=(N,K))
        true_m = self.nominal(r) + c.wafer_noise*rng.normal(size=K) + c.local_noise*local
        true_y = self.perf(true_m) + c.performance_noise*rng.normal(size=N)
        observed_y = true_y + c.performance_measurement_noise*rng.normal(size=N)
        measured = true_m + c.measurement_noise*rng.normal(size=(N,K))
        mask = np.zeros((N,K), dtype=bool)
        for k in range(K):
            mask[rng.choice(N, c.points, replace=False), k] = True
        return Observation(np.array(r, copy=True), np.where(mask, measured, np.nan), observed_y), true_y


def regression(x, y, degree):
    return make_pipeline(PolynomialFeatures(degree=degree, include_bias=False),
                         StandardScaler(), Ridge(alpha=10.)).fit(x, y)


def gradient(fun, r, eps=1e-4):
    delta = eps*np.eye(len(r))
    return np.array([(fun(np.clip(r+d,-1,1))-fun(np.clip(r-d,-1,1))) /
                     max(np.linalg.norm(np.clip(r+d,-1,1)-np.clip(r-d,-1,1)),1e-12)
                     for d in delta])


def propose(history, method, cfg, rng):
    # Only receives observed data, never the World or hidden metrics.
    x = np.stack([o.recipe for o in history])
    y = np.array([np.median(o.performance) for o in history])
    r = x[np.argmax(y)].copy()
    direct = regression(x, y, cfg.degree)
    objective = lambda z: float(direct.predict(z[None])[0])
    if method != 'direct':
        metrics = np.stack([o.metrics for o in history])
        perf = np.stack([o.performance for o in history])
        means = np.nanmean(metrics, axis=1)
        g = regression(x, means, cfg.degree)
        # Simple within-wafer imputation, independent of the performance target.
        # All three methods get identical measurements; direct deliberately ignores K.
        filled = np.where(np.isfinite(metrics), metrics, means[:,None,:])
        f = regression(filled.reshape(-1,K), perf.ravel(), cfg.degree)
        mediated = lambda z: float(f.predict(g.predict(z[None]))[0])
        objective = mediated
        if method == 'rpd':
            # Rare upper tail pooled across observed devices; require observed support.
            heroes = perf >= np.quantile(perf, .95)
            rows = metrics[heroes]
            counts = np.isfinite(rows).sum(axis=0)
            supported = counts >= 3
            target = np.divide(np.nansum(rows, axis=0), counts,
                               out=np.zeros(K), where=counts>0)
            center = g.predict(r[None])[0]
            target = np.where(supported, target, center)
            scale = np.maximum(np.nanstd(metrics, axis=(0,1)), .1)
            # Sensitivity in the observed performance model: ignore irrelevant axes.
            # The performance model is in metric space; compute unbounded derivative
            # below because metrics need not lie within the recipe bounds.
            e = 1e-4*np.eye(K)
            sensitivity = np.abs((f.predict(center+e)-f.predict(center-e))/(2e-4))*scale
            weight = supported * sensitivity * counts/(counts+5)
            if weight.sum() > 1e-10:
                weight /= weight.sum()
                objective = lambda z: -float(np.sum(weight*((g.predict(z[None])[0]-target)/scale)**2))
    grad = gradient(objective, r)
    norm = np.linalg.norm(grad)
    if norm < 1e-10:
        grad = rng.normal(size=D); norm = np.linalg.norm(grad)
    candidate = np.clip(r + cfg.step_size*grad/norm, -1, 1)
    if np.min(np.linalg.norm(x-candidate, axis=1)) < 1e-6:
        direction = rng.normal(size=D); candidate = np.clip(r+cfg.step_size*direction/np.linalg.norm(direction),-1,1)
    return candidate


def campaign(seed, cfg):
    world = World(seed, cfg)
    rng = np.random.default_rng(seed+100000)
    # Same initial recipes, exogenous wafer disturbances and budgets for all methods.
    doe = rng.uniform(-1,1,(cfg.doe,D))
    initial = [world.sample(r, seed*100000+1000+i)[0] for i,r in enumerate(doe)]
    rows = []
    for method in METHODS:
        history = initial.copy()
        opt_rng = np.random.default_rng(seed+200000)
        for t in range(cfg.steps+1):
            medians = np.array([np.median(o.performance) for o in history])
            incumbent = history[int(np.argmax(medians))].recipe
            # Held-out evaluation at every step; never returned to propose().
            confirm = np.stack([world.sample(incumbent, seed*100000+50000+j)[1]
                                for j in range(cfg.replicates)])
            rows.append(dict(seed=seed,method=method,wafers=len(history),
                             observed_best_median=medians.max(),
                             observed_best_hero=max(np.quantile(o.performance,.98) for o in history),
                             confirmed_mean=confirm.mean(),
                             confirmed_median=np.median(confirm,axis=1).mean(),
                             confirmed_hero=np.quantile(confirm,.98,axis=1).mean()))
            if t < cfg.steps:
                r = propose(history, method, cfg, opt_rng)
                history.append(world.sample(r, seed*100000+1000+len(history))[0])
    return rows


def self_test():
    cfg = Config(doe=8, steps=2, replicates=2, degree=1)
    world = World(0,cfg)
    r = np.zeros(D)
    o,y = world.sample(r,42)
    assert o.metrics.shape == (N,K) and o.performance.shape == (N,)
    assert np.all(np.isfinite(o.metrics).sum(axis=0)==cfg.points)
    _, y2 = World(0,replace(cfg,measurement_noise=100)).sample(r,42)
    np.testing.assert_array_equal(y,y2)
    _, y3 = World(0,replace(cfg,points=50)).sample(r,42)
    np.testing.assert_array_equal(y,y3)
    rows = pd.DataFrame(campaign(0,cfg))
    assert len(rows)==len(METHODS)*(cfg.steps+1)
    assert rows.query('wafers==8').confirmed_mean.nunique()==1
    assert rows.groupby('method').wafers.max().eq(10).all()
    assert np.isfinite(rows.select_dtypes('number')).all().all()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,default=10)
    p.add_argument('--out',default='results_v5')
    p.add_argument('--test',action='store_true')
    p.add_argument('--quick',action='store_true')
    args=p.parse_args(); self_test()
    if args.test: print('Self-tests passed'); return
    import matplotlib.pyplot as plt
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    base=Config(doe=16,steps=6,replicates=4,degree=1) if args.quick else Config()
    scenarios={'sparse':base,'dense':replace(base,points=50),
               'weak_control':replace(base,control=0.),
               'high_noise':replace(base,performance_noise=.5),
               'linear':replace(base,nonlinearity=0.)}
    records=[]
    for name,cfg in scenarios.items():
        for seed in range(args.seeds):
            records.extend(dict(scenario=name,**r) for r in campaign(seed,cfg))
        print(name,flush=True)
    df=pd.DataFrame(records); df.to_csv(out/'trajectories.csv',index=False)
    final=df[df.wafers==df.wafers.max()]
    final.to_csv(out/'final_recipes.csv',index=False)
    summary=final.groupby(['scenario','method']).confirmed_mean.agg(['mean','std','count'])
    summary.to_csv(out/'summary.csv'); print(summary.to_string())
    for scenario,sub in df.groupby('scenario'):
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,col,title in zip(axes,['confirmed_median','confirmed_hero'],['Wafer median (confirmed)','Hero P98 (confirmed)']):
            for method,s in sub.groupby('method'):
                stats=s.groupby('wafers')[col].agg(['mean','std','count'])
                se=stats['std'].fillna(0)/np.sqrt(stats['count'])
                ax.plot(stats.index,stats['mean'],label=method)
                ax.fill_between(stats.index,stats['mean']-se,stats['mean']+se,alpha=.15)
            ax.set(xlabel='Optimization wafers',ylabel='Performance',title=title); ax.legend()
        fig.tight_layout(); fig.savefig(out/f'{scenario}.png',dpi=150); plt.close(fig)

if __name__=='__main__': main()
