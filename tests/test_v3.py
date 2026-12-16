import pytest
pytestmark = pytest.mark.legacy
import numpy as np
from led_inverse import led, observe, design, heroes, hero_inverse, groups, campaign, JGRID

def test_physics():
    z=np.zeros((4,8)); z[1,3]=.5; z[2,4]=-1; z[3,0]=-.5
    iv,y,inj=led(z)
    assert np.isfinite(iv).all()
    assert (np.diff(iv[:,:len(JGRID)],axis=1)>0).all()
    assert ((0<y)&(y<1)).all() and ((0<inj)&(inj<=1)).all()
    assert y[3]>y[0]
    assert np.allclose(y[:3],y[0])
    assert iv[1,len(JGRID)-1]>iv[0,len(JGRID)-1]
    assert iv[2,-1]>iv[0,-1]

def test_observation_boundary():
    w,o=observe(np.zeros(6),42,sites=0)
    assert w["recipe"].shape==(6,)
    assert np.isnan(w["mu"]).all() and np.isinf(w["sd"]).all()
    assert not set(o).intersection(w.keys()-{"iv"})
    assert heroes(w)[0].any()

def test_inverse_missing_and_holdout():
    a,b=design(42)
    w=[observe(r,100+i,sites=0)[0] for i,r in enumerate(a)]
    h=[observe(a[0],999,sites=0)[0]]
    score,records=hero_inverse(w,b,query_wafers=h)
    assert np.isfinite(score).all()
    assert len(records)>0 and all(r["wafer"]==0 for r in records)
    assert all(0<=r["score"]<=1 for r in records)

def test_equal_budget():
    rows=campaign(18,sites=0,budget=1,methods=["BO-UCB","RPD inverse"])
    assert len(rows)==2 and all(r["wafers"]==26 for r in rows)
    assert all(0<r["iqe"]<1 for r in rows)
