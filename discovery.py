"""Grouped rare-performance discovery. No inference from discovery data."""
import numpy as np
import pandas as pd
from rpd import apply_rule, scores

def group_split(df, group, seed=42, fraction=.33):
    if not 0 < fraction < 1 or df[group].isna().any():
        raise ValueError("Invalid group or fraction")
    groups=df[group].unique()
    if len(groups)<3:
        raise ValueError("At least three independent groups required")
    rng=np.random.default_rng(seed)
    held=rng.permutation(groups)[:max(1,min(len(groups)-2,round(len(groups)*fraction)))]
    mask=df[group].isin(held)
    return df.loc[~mask].copy(),df.loc[mask].copy()

def validate_inputs(df,features,target,group):
    if not features or len(set(features))!=len(features) or target==group or {target,group}&set(features):
        raise ValueError("Select distinct predictor columns excluding target and group")
    if any(f.startswith("truth_") for f in features):
        raise ValueError("Synthetic truth cannot be used for discovery")
    if not np.isfinite(df[[target,*features]].to_numpy(dtype=float)).all():
        raise ValueError("Predictors and target must be finite numeric values")
    if df[group].isna().any():
        raise ValueError("Group labels cannot be missing")

def beam_search(train, features, event, depth=3, beam=40, support=100, top=8):
    event=np.asarray(event,dtype=bool)
    if len(event)!=len(train) or not event.any() or event.all():
        raise ValueError("Discovery requires positive and negative events")
    if not 1<=depth<=4 or beam<1 or support<1 or top<1:
        raise ValueError("Invalid search limits")
    atoms=[]
    for f in features:
        x=train[f].to_numpy(dtype=float)
        for q in [.1,.2,.3,.5,.7,.8,.9]:
            v=float(np.quantile(x,q))
            for op in ("<=",">"):
                rule=(f,op,v)
                if any(rule==a[0] for a in atoms): continue
                m=x<=v if op=="<=" else x>v
                if support<=m.sum()<len(x): atoms.append((rule,m))
    frontier=[((),np.ones(len(train),bool))]
    candidates={}
    for _ in range(depth):
        layer={}
        for rule,mask in frontier:
            for atom,amask in atoms:
                if atom[0] in {a[0] for a in rule}: continue
                new=tuple(sorted((*rule,atom)))
                if new in layer: continue
                m=mask&amask
                if m.sum()<support: continue
                stat=scores(m,event)
                if stat["wracc"]<=0: continue
                layer[new]=(m,stat)
        best=sorted(layer.items(),key=lambda z:z[1][1]["wracc"],reverse=True)[:beam]
        candidates.update(best)
        frontier=[(r,m) for r,(m,s) in best]
        if not frontier: break
    selected=[]
    for r,(m,s) in sorted(candidates.items(),key=lambda z:z[1][1]["wracc"],reverse=True):
        if any((m&other).sum()/(m|other).sum()>.5 for _,other,_ in selected): continue
        selected.append((r,m,s))
        if len(selected)==top: break
    return [(r,s) for r,m,s in selected]

def group_interval(mask,event,groups,seed=42,draws=2000):
    """Percentile cluster bootstrap, conditional on frozen rule and threshold."""
    mask=np.asarray(mask,bool); event=np.asarray(event,bool)
    if draws<1: raise ValueError("draws must be positive")
    table=pd.DataFrame({"n":1,"m":mask.astype(int),"e":event.astype(int),
                        "k":(mask&event).astype(int),"g":groups}).groupby("g")[["n","m","e","k"]].sum()
    a=table.to_numpy(); g=len(a)
    out={"groups":g,"groups_with_events":int((a[:,2]>0).sum()),"groups_with_rule":int((a[:,1]>0).sum()),
         "groups_with_rule_events":int((a[:,3]>0).sum()),"lift_low":np.nan,"lift_high":np.nan,"bootstrap_valid":0.}
    if g<5: return out
    idx=np.random.default_rng(seed).integers(g,size=(draws,g))
    n,m,e,k=a[idx].sum(axis=1).T
    valid=(m>0)&(e>0)
    out["bootstrap_valid"]=float(valid.mean())
    if valid.mean()>=.95:
        lift=k[valid]*n[valid]/(m[valid]*e[valid])
        out["lift_low"],out["lift_high"]=np.quantile(lift,[.025,.975])
    return out

def within_group_lift(mask,event,groups):
    """Observed vs expected hits under within-group independence, descriptive."""
    t=pd.DataFrame({"n":1,"m":np.asarray(mask,int),"e":np.asarray(event,int),
                    "k":np.asarray(mask&event,int),"g":groups}).groupby("g").sum()
    expected=(t.m*t.e/t.n).sum()
    return float(t.k.sum()/expected) if expected>0 else np.nan

def analyze(df,features,target,group,quantile=.99,threshold=None,depth=3,seed=42,support=100,draws=1000,direction="high"):
    validate_inputs(df,features,target,group)
    if direction not in ("high","low") or not 0<quantile<1: raise ValueError("Invalid event definition")
    train,test=group_split(df,group,seed)
    if threshold is None:
        threshold=float(train[target].quantile(quantile if direction=="high" else 1-quantile))
    if not np.isfinite(threshold): raise ValueError("Threshold must be finite")
    is_event=lambda frame: (frame[target].to_numpy()>threshold if direction=="high" else frame[target].to_numpy()<threshold)
    train_event,test_event=is_event(train),is_event(test)
    rules=beam_search(train,features,train_event,depth=depth,support=support)
    rows=[]
    for rule,stat in rules:
        mask=apply_rule(test,rule)
        s=scores(mask,test_event)
        if not mask.any(): s["rate"]=s["lift"]=np.nan
        rows.append({"rule":" & ".join(f"{f} {op} {v:.6g}" for f,op,v in rule),
            "train_lift":stat["lift"],**s,
            "within_group_lift":within_group_lift(mask,test_event,test[group].to_numpy()),
            **group_interval(mask,test_event,test[group].to_numpy(),seed,draws)})
    return {"threshold":threshold,"direction":direction,"train_prevalence":float(train_event.mean()),
            "test_prevalence":float(test_event.mean()),"train_groups":int(train[group].nunique()),
            "test_groups":int(test[group].nunique()),"rules":[r for r,s in rules],
            "report":pd.DataFrame(rows),"test":test}
