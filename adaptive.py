"""Defensive Gaussian-mixture importance sampling with a frozen pilot."""
import numpy as np
from optics import loss_event

def adaptive_is(event=loss_event,dim=2,pilot=30000,n=50000,seed=42,alpha=.25,delta=.05):
    if not 0<alpha<=1 or not 0<delta<1 or min(pilot,n,dim)<1:
        raise ValueError("Invalid sampling parameters")
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(pilot,dim))
    hit=x[np.asarray(event(x),bool)]
    # Retain symmetric positive/negative directions rather than average opposite modes.
    if len(hit):
        anchor=hit[np.argmax(np.linalg.norm(hit,axis=1))]
        side=hit@anchor>=0
        means=np.array([h.mean(axis=0) for h in (hit[side],hit[~side]) if len(h)])
    else: means=np.zeros((1,dim))
    means=np.clip(means,-6,6)
    choice=rng.integers(len(means),size=n)
    shift=means[choice].copy(); shift[rng.random(n)<alpha]=0
    z=rng.normal(size=(n,dim))+shift
    # q/p = alpha + (1-alpha)*mean(exp(z.mu - ||mu||^2/2))
    log_ratio=z@means.T-.5*np.sum(means**2,axis=1)
    if alpha==1: weights=np.ones(n)
    else:
        log_mix=np.logaddexp.reduce(log_ratio,axis=1)-np.log(len(means))
        weights=np.exp(-np.logaddexp(np.log(alpha),np.log1p(-alpha)+log_mix))
    values=weights*np.asarray(event(z),bool)
    p=float(values.mean())
    se=float(values.std(ddof=1)/np.sqrt(n)) if n>1 else np.nan
    radius=np.sqrt(np.log(2/delta)/(2*n))/alpha
    nominal=rng.normal(size=(n,dim)); mc=np.asarray(event(nominal),bool)
    return {"estimate":p,"se":se,"absolute_ci":(max(0.,p-radius),min(1.,p+radius)),
            "nominal_estimate":float(mc.mean()),"nominal_se":float(mc.std(ddof=1)/np.sqrt(n)) if n>1 else np.nan,
            "pilot_hits":len(hit),"proposal_hits":int(np.asarray(event(z),bool).sum()),
            "max_weight":float(weights.max()),"ess":float(weights.sum()**2/(weights@weights)),
            "means":means.tolist(),"pilot_cost":pilot,"evaluation_cost":n,"comparison_mc_cost":n}

if __name__=="__main__":
    print(adaptive_is())
