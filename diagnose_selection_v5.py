import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from synthetic_rpd_v5 import World,D,N,K
from benchmark_bo_v5 import CFG,propose as bo
from run_extended_v5 import propose as grad

def run(seed):
    w=World(seed,CFG); rng=np.random.default_rng(seed+100000)
    initial=[w.sample(r,seed*100000+1000+i)[0] for i,r in enumerate(rng.uniform(-1,1,(CFG.doe,D)))]
    noise=[]; eps=[]
    for j in range(256):
        q=np.random.default_rng(seed*100000+80000+j)
        local=.65*(w.spatial@q.normal(size=(N,K))@w.mix)+.35*q.normal(size=(N,K))
        noise.append(CFG.wafer_noise*q.normal(size=K)+CFG.local_noise*local)
        eps.append(CFG.performance_noise*q.normal(size=N))
    noise=np.array(noise); eps=np.array(eps)
    def oracle(r):
        return (w.perf((w.nominal(r)+noise).reshape(-1,K)).reshape(-1,N)+eps).mean()
    out=[]
    for method in ['rpd','bo_ei']:
        hist=initial.copy(); rng=np.random.default_rng(seed+200000); vals=[oracle(o.recipe) for o in hist]
        for t in range(CFG.steps+1):
            i=np.argmax([np.median(o.performance) for o in hist]); j=np.argmax(vals)
            out.append(dict(seed=seed,method=method,wafers=len(hist),selected=vals[i],oracle_best=vals[j],selection_loss=vals[j]-vals[i],last=vals[-1],selected_index=i,oracle_index=j))
            if t<CFG.steps:
                r=grad(hist,method,CFG,rng) if method=='rpd' else bo(hist,method,rng)
                hist.append(w.sample(r,seed*100000+1000+len(hist))[0]); vals.append(oracle(r))
    return out
if __name__=='__main__':
    import sys
    a,b=map(int,sys.argv[1:3]); out=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for seed,rows in zip(range(a,b),pool.map(run,range(a,b))):
            out.extend(rows); pd.DataFrame(out).to_csv(f'selection_{a}_{b}.csv',index=False);print('seed',seed,flush=True)
