import numpy as np
import pandas as pd
from rpd import synthetic,FEATURES
from discovery import analyze,group_split,group_interval,within_group_lift,beam_search
from optics import transmission,optical_population
from adaptive import adaptive_is

def test_group_split():
    df=synthetic(wafers=9,per_wafer=30)
    a,b=group_split(df,"wafer")
    assert set(a.wafer).isdisjoint(b.wafer)
    assert len(a)+len(b)==len(df)

def test_rule_discovery_and_frozen_threshold():
    df=synthetic()
    r=analyze(df,FEATURES,"eqe","wafer",depth=2,draws=100)
    train,_=group_split(df,"wafer")
    assert r["threshold"]==train.eqe.quantile(.99)
    assert r["report"].lift.max()>5
    assert r["report"].rule.str.contains("diameter_nm").any()

def test_group_confounding():
    group=np.repeat(np.arange(5),20)
    event=group==0; mask=group==0
    assert within_group_lift(mask,event,group)==1
    assert group_interval(mask,event,group,draws=100)["groups"]==5

def test_three_way():
    rng=np.random.default_rng(42)
    x=rng.normal(size=(10000,3))
    df=pd.DataFrame(x,columns=list("abc"))
    event=(x>0).all(axis=1)
    rules=beam_search(df,list("abc"),event,depth=3,support=100)
    assert any(len(r)==3 and s["rate"]>.98 for r,s in rules)

def test_optical_model():
    assert np.isclose(transmission(np.zeros((1,2)))[0],1)
    z=np.random.default_rng(42).normal(size=(1000,2))
    t=transmission(z)
    assert np.all((0<=t)&(t<=1))
    assert len(optical_population(groups=3,per_group=10))==30

def test_importance_sampling():
    r=adaptive_is(event=lambda x:x[:,0]>2,dim=1,pilot=10000,n=40000)
    assert abs(r["estimate"]-.0227501)<.005
    assert r["max_weight"]<=4+1e-10
    assert r["absolute_ci"][0]<=.0227501<=r["absolute_ci"][1]
    assert r["pilot_cost"]==10000

def test_null_proposal():
    r=adaptive_is(event=lambda x:np.zeros(len(x),bool),pilot=100,n=100)
    assert r["estimate"]==0 and r["pilot_hits"]==0
