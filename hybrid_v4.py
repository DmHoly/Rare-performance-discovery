"""V4: performance-informed inverse design in observable metric space."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score
from led_inverse import (observe, coefficients, JGRID, q, d, VT, design, choose,
                         groups, heroes, make_wafer, RECIPE)

METRICS=["V at low current","mid-current log slope","high-current differential resistance",
         "reverse log leakage","IV curvature"]
# Five deterministic descriptors from measured IV, no IQE/EQE in features.
def metrics(iv):
    v=iv[:,:-1]; j=JGRID; l=np.log10(j)
    return np.column_stack([v[:,3],(v[:,8]-v[:,5])/(l[8]-l[5]),
        (v[:,-1]-v[:,-3])/(j[-1]-j[-3]),iv[:,-1],
        (v[:,10]-v[:,8])/(l[10]-l[8])-(v[:,6]-v[:,4])/(l[6]-l[4])])

def peak_eqe(oracle):
    """External photons / terminal electrons, on a fixed terminal-current grid.
    Constant LEE 0.42, no heating. Intrinsic IQE remains a separate quantity."""
    z=oracle["base"]+oracle["a"]+oracle["h"]
    A,B,C,Rs,Rsh,m,n,j0=coefficients(z)
    v=oracle["iv"][:,:-1]-Rs[:,None]*JGRID
    N=1e18*np.exp(np.clip((v-2.65)/(m[:,None]*VT),-90,35))
    Ne=1e18*np.exp(-2.65/(m*VT))
    radiative=q*d*B[:,None]*(N*N-Ne[:,None]**2)
    curve=np.clip(.42*radiative/JGRID,0,.42)
    return curve.max(axis=1)

def wafer(recipe,seed,**kw):
    w,o=observe(recipe,seed,**kw)
    truth=peak_eqe(o)
    rng=np.random.default_rng(seed+991827)
    w["y"]=np.clip(truth+rng.normal(0,.002,len(truth)),0,1)
    w["y2"]=np.clip(truth+rng.normal(0,.002,len(truth)),0,1)
    w["x"]=metrics(w["iv"])
    return w,truth

def raw_features(w,met=False):
    return np.column_stack([w["x"],w["mu"]]) if met else w["x"]

def transform(w,center,scale,met=False):
    x=(raw_features(w,met)-center)/scale
    x=np.where(np.isfinite(x),x,0.)
    if met:
        # Shrink uncertain imputed metrology toward training mean; missing => zero.
        u=w["sd"]/scale[5:]
        x[:,5:]/=1+u**2
    return np.clip(x,-8,8)

def scaling(wafers,met):
    x=np.concatenate([raw_features(w,met) for w in wafers])
    center=np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0 for v in x.T])
    scale=np.array([max(np.std(v[np.isfinite(v)]),1e-6) if np.isfinite(v).any() else 1 for v in x.T])
    return center,scale

def target(w): return (w["y"]+w["y2"])/2

def fit_performance(wafers,met=False,degree=2):
    center,scale=scaling(wafers,met)
    x=np.concatenate([transform(w,center,scale,met) for w in wafers])
    y=np.concatenate([target(w) for w in wafers])
    weight=np.concatenate([np.full(len(w["y"]),1/len(w["y"])) for w in wafers])
    model=make_pipeline(PolynomialFeatures(degree,include_bias=False),StandardScaler(),Ridge(alpha=1.))
    model.fit(x,y,ridge__sample_weight=weight)
    return model,center,scale

def performance_cv(wafers,met=False):
    # All repetitions and all devices of a recipe go into the same fold.
    r=np.array([w["recipe"] for w in wafers])
    _,group=np.unique(r,axis=0,return_inverse=True)
    preds=[None]*len(wafers); linear=[None]*len(wafers); single=[None]*len(wafers)
    for train,test in GroupKFold(n_splits=3).split(r,groups=group):
        tr=[wafers[i] for i in train]
        model,center,scale=fit_performance(tr,met,2)
        lin,_,_=fit_performance(tr,met,1)
        x=np.concatenate([transform(w,center,scale,met) for w in tr])
        y=np.concatenate([target(w) for w in tr])
        wt=np.concatenate([np.full(len(w["y"]),1/len(w["y"])) for w in tr])
        singles=[Ridge(alpha=.1).fit(x[:,j:j+1],y,sample_weight=wt) for j in range(x.shape[1])]
        for i in test:
            v=transform(wafers[i],center,scale,met)
            preds[i]=model.predict(v); linear[i]=lin.predict(v)
            single[i]=np.column_stack([m.predict(v[:,j:j+1]) for j,m in enumerate(singles)])
    y=np.concatenate([target(w) for w in wafers]); p=np.concatenate(preds)
    # Within-wafer R2 removes the easy between-wafer contribution.
    yc=np.concatenate([target(w)-target(w).mean() for w in wafers])
    pc=np.concatenate([v-v.mean() for v in preds])
    return dict(preds=preds,r2=r2_score(y,p),within_r2=r2_score(yc,pc),
                linear_r2=r2_score(y,np.concatenate(linear)),
                single_r2=[r2_score(y,v) for v in np.concatenate(single).T])

def forward(wafers,bank,center,scale,met=False):
    """Fit recipe -> mean of observable signature; model dispersion separately.
    Forward model sees one mean per wafer, then one mean per distinct recipe.
    Uses raw sparse metrology averages (not imputed device pseudo-replicates)."""
    r=np.array([w["recipe"] for w in wafers]); ur,ix=np.unique(r,axis=0,return_inverse=True)
    means=[]
    for w in wafers:
        m=w["x"].mean(0)
        if met: m=np.r_[m,[v.mean() if len(v) else np.nan for _,v in w["met"]]]
        means.append((m-center)/scale)
    means=np.asarray(means); p=means.shape[1]
    pred=np.zeros((len(bank),p)); fitted=np.zeros_like(means); cv=np.zeros(p); err=np.ones(p)
    for j in range(p):
        valid=[]; yy=[]
        for i in range(len(ur)):
            v=means[(ix==i)&np.isfinite(means[:,j]),j]
            if len(v): valid.append(i); yy.append(v.mean())
        if len(valid)<5: continue
        x=ur[valid]; y=np.array(yy)
        mod=Ridge(alpha=.7).fit(x,y)
        pred[:,j]=mod.predict(bank); fitted[:,j]=mod.predict(r)
        loo=[]; null=[]
        for k in range(len(y)):
            keep=np.arange(len(y))!=k
            loo.append(Ridge(alpha=.7).fit(x[keep],y[keep]).predict(x[k:k+1])[0])
            null.append(y[keep].mean())
        mse=np.mean((y-loo)**2)
        cv[j]=1-mse/max(np.mean((y-null)**2),1e-12)
        err[j]=np.sqrt(mse)
    # Empirical joint residuals, keeping cross-metric covariance. Missing entries
    # are zero-centered and uncertainty is separately inflated; approximate only.
    wr=np.where(np.isfinite(means),means-fitted,0.)
    wr-=wr.mean(0)
    local=[]
    for w in wafers:
        x=transform(w,center,scale,met); local.append(x-x.mean(0))
    lr=np.concatenate(local); lr-=lr.mean(0)
    return pred,wr,lr,cv,err

def candidate_draws(pred,wr,lr,err,seed,draws=64):
    rng=np.random.default_rng(seed)
    # Shared random draws across recipes reduce numerical comparison noise.
    # Includes recipe-model error conservatively (may double-count repeat noise).
    residual=wr[rng.integers(len(wr),size=draws)]+lr[rng.integers(len(lr),size=draws)]
    residual+=rng.normal(size=residual.shape)*.5*err
    return np.clip(pred[:,None,:]+residual[None,:,:],-8,8)

def prototypes(wafers,cv,center,scale,met=False):
    """One validated target per wafer; keep alternative hero modes separate.
    No target is accepted just because its measured EQE is high."""
    targets=[]; info=[]
    for i,w in enumerate(wafers):
        h,c=heroes(w); p=cv["preds"][i]
        if not h.any() or not c.any(): continue
        # Held-out prediction must also put the hero in its own predicted top quartile.
        ok=h&(p>=np.quantile(p,.75))&(p>np.median(p[c]))
        if not ok.any(): continue
        x=transform(w,center,scale,met)
        k=np.flatnonzero(ok)[np.argmax(p[ok])]
        # Target is a joint vector from one real device, not coordinate-wise maxima.
        # Missing proxy gets no target weight.
        weight=np.ones(x.shape[1])
        if met: weight[5:]=1/(1+(w["sd"][k]/scale[5:])**2)
        targets.append(x[k]); info.append(dict(wafer=i,device=int(k),observed=float(target(w)[k]),
                                              predicted=float(p[k]),weight=weight))
    if not targets: return np.empty((0,len(center))),[]
    order=np.argsort([a["predicted"] for a in info])[-12:]
    return np.asarray(targets)[order],[info[i] for i in order]

def evaluate(wafers,bank,seed=0,met=False,draws=64):
    cv=performance_cv(wafers,met)
    model,center,scale=fit_performance(wafers,met)
    pred,wr,lr,rel,err=forward(wafers,bank,center,scale,met)
    sample=candidate_draws(pred,wr,lr,err,seed,draws)
    predicted=np.clip(model.predict(sample.reshape(-1,sample.shape[-1])),0,.42).reshape(sample.shape[:2])
    expected=predicted.mean(1)
    t,info=prototypes(wafers,cv,center,scale,met)
    # Require positive out-of-recipe local prediction and some forward predictability.
    active=bool(cv["r2"]>.10 and cv["within_r2"]>0 and (rel>0).sum()>=2 and len(t)>0)
    if len(t):
        weight=np.array([a["weight"] for a in info])
        # Do NOT ignore a target dimension simply because it is not controllable.
        # The distance should expose the mismatch, not make it disappear.
        diff=sample[:,:,None,:]-t[None,None,:,:]
        distance=(diff**2*weight[None,None,:,:]).sum(-1)/weight.sum(1)
        nearest=distance.min(2)
        loss=nearest.mean(1)
        near=(nearest<.5).mean(1)
        # Compare with already-tested recipes; if no candidate can plausibly
        # approach a target at wafer scale, abstain.
        active=active and bool(near.max()>=.05)
    else:
        loss=np.full(len(bank),np.inf); near=np.zeros(len(bank))
    return dict(cv=cv,forward_cv=rel,mean_signature=pred,expected_eqe=expected,
                loss=loss,near=near,targets=t,info=info,active=active,
                center=center,scale=scale,predicted=predicted)

def bank_design(seed):
    a,b=design(seed)
    rng=np.random.default_rng(seed+801)
    # Genuine hybrids involving >2 anchors, as well as line interpolations.
    weights=rng.dirichlet(np.full(len(a),.35),size=96)
    return a,np.unique(np.vstack([b,weights@a]),axis=0)

METHODS=["Random","Response surface","BO-EI","BO-UCB","BO-IV-all","RPD inverse",
         "Metric-mediated","RPD hybrid"]
def choose_v4(wafers,bank,method,seed,met=False):
    if method not in METHODS[-2:]:
        return choose(wafers,bank,method,seed),None
    out=evaluate(wafers,bank,seed,met)
    r,*_=groups(wafers); unused=np.min(cdist(bank,r),axis=1)>1e-8
    if not out["active"]:
        return choose(wafers,bank,"BO-UCB",seed),out
    rank=lambda a:(rankdata(a)-1)/max(1,len(a)-1)
    # Equal inputs and gate: the only difference is the hero-target objective.
    score=rank(out["expected_eqe"])
    if method=="RPD hybrid":
        score=.6*score+.4*rank(-out["loss"])
    score[~unused]=-np.inf
    return int(np.argmax(score)),out

def experiment(seed,sites=12,missing=.2,noise=.32,mode="mixed",budget=6,methods=METHODS,met=False):
    anchor,bank=bank_design(seed)
    kw=dict(sites=sites,missing=missing,noise=noise,hero_mode=mode)
    initial=[wafer(r,seed*10000+j*10+k,**kw)[0] for j,r in enumerate(anchor) for k in range(2)]
    threshold=np.quantile(np.concatenate([w["y"] for w in initial]),.95)
    rows=[]; history=[]
    for method in methods:
        wafers=initial.copy(); active=[]
        for step in range(budget+1):
            r,y,n,var=groups(wafers); best=r[np.argmax(y)]
            history.append(dict(seed=seed,method=method,step=step,wafers=len(wafers),best_observed=y.max()))
            if step==budget: break
            idx,out=choose_v4(wafers,bank,method,seed+step,met)
            active.append(bool(out and out["active"]))
            for k in range(2):
                wafers.append(wafer(bank[idx],seed*10000+2000+step*10+k,**kw)[0])
        confirmation=np.array([wafer(best,seed*10000+5000+k,**kw)[1] for k in range(12)])
        rows.append(dict(seed=seed,method=method,met=met,mode=mode,noise=noise,sites=sites,
            wafers=len(wafers),eqe=confirmation.mean(),yield_hero=(confirmation>threshold).mean(),
            repeat_sd=np.sqrt(var),activation=np.mean(active),recipe=best.tolist()))
    return rows,history
