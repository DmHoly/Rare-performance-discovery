"""Minimal reproducible rare-performance discovery benchmark."""
import itertools
import numpy as np
import pandas as pd

FEATURES = ['diameter_nm','density_1e9','active_nm','voltage_v','radius','noise_feature']

def synthetic(seed=42, wafers=30, per_wafer=1000):
    rng=np.random.default_rng(seed)
    n=wafers*per_wafer
    x=rng.normal(size=(n,6)); wafer=np.repeat(np.arange(wafers),per_wafer)
    a=(x[:,0]>1.05)&(x[:,1]<-1.05)
    b=(x[:,2]<-1.05)&(x[:,3]>1.05)
    eqe=15+0.35*x[:,4]+rng.normal(0,.35,wafers)[wafer]+rng.normal(0,.65,n)+5*a+4.5*b
    df=pd.DataFrame(x,columns=FEATURES)
    for name,offset,scale in zip(FEATURES,[150,2,12,3,0.5,0],[12,.25,1.2,.12,.15,1]):
        df[name]=offset+scale*df[name]
    return df.assign(wafer=wafer,eqe=eqe,truth_a=a,truth_b=b)

def scores(mask,event):
    n=int(mask.sum()); k=int((mask&event).sum()); total=int(event.sum()); base=float(event.mean())
    rate=k/n if n else 0
    return dict(n=n,events=k,rate=rate,lift=rate/base if base else np.nan,recall=k/total if total else np.nan,wracc=n/len(event)*(rate-base))

def discover(train, threshold, features=FEATURES, min_support=100):
    event=train.eqe.to_numpy()>threshold
    atoms=[]
    for f in features:
        x=train[f].to_numpy()
        for q in [.1,.2,.3,.7,.8,.9]:
            v=float(np.quantile(x,q)); op='<=' if q<.5 else '>'
            atoms.append((f,op,v,x<=v if op=='<=' else x>v))
    rules=[]
    for a,b in itertools.chain(((a,None) for a in atoms),itertools.combinations(atoms,2)):
        if b is not None and a[0]==b[0]: continue
        mask=a[3] if b is None else a[3]&b[3]
        if mask.sum()<min_support: continue
        rule=(a[:3],) if b is None else (a[:3],b[:3])
        rules.append((rule,scores(mask,event)))
    return sorted(rules,key=lambda z:z[1]['wracc'],reverse=True)

def apply_rule(data,rule):
    mask=np.ones(len(data),dtype=bool)
    for f,op,v in rule:
        x=data[f].to_numpy(); mask &= (x<=v if op=='<=' else x>v)
    return mask

def run():
    df=synthetic(); train=df[df.wafer<20]; test=df[df.wafer>=20]
    threshold=float(train.eqe.quantile(.99)); event=test.eqe.to_numpy()>threshold
    ranked=discover(train,threshold); selected=[]; masks=[]
    # Remove near-duplicate rules using training coverage only.
    for rule,stat in ranked:
        mask=apply_rule(train,rule)
        if any((mask&m).sum()/(mask|m).sum()>.35 for m in masks): continue
        selected.append((rule,stat)); masks.append(mask)
        if len(selected)==5: break
    rows=[]
    for rule,stat in selected:
        mask=apply_rule(test,rule); s=scores(mask,event)
        rows.append(dict(rule=' & '.join(f'{f} {op} {v:.4g}' for f,op,v in rule),train_lift=stat['lift'],**s))
    report=pd.DataFrame(rows)
    print(f'Threshold: {threshold:.3f}; test prevalence: {event.mean():.3%}')
    print(report.to_string(index=False,float_format=lambda x:f'{x:.3f}'))
    return df,report,threshold

if __name__=='__main__': run()
