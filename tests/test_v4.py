import pytest
pytestmark = pytest.mark.legacy
import numpy as np
from scipy.optimize import linprog
from hybrid_v4 import (wafer, metrics, bank_design, performance_cv, evaluate,
                       choose_v4, experiment, peak_eqe)
from led_inverse import make_wafer, JGRID

def test_peak_eqe_and_observations():
    w,o=make_wafer(np.zeros(6),42,sites=0)
    y=peak_eqe(o)
    assert np.all((y>=0)&(y<=.42))
    obs,truth=wafer(np.zeros(6),42,sites=0)
    assert np.allclose(y,truth)
    assert obs["x"].shape==(len(y),5)
    assert np.allclose(obs["x"],metrics(obs["iv"]))
    assert not {"base","a","h","iqe"}.intersection(obs)

def test_hybrid_bank():
    a,b=bank_design(42)
    assert len(b)>len(a)
    for r in b[::20]:
        fit=linprog(np.zeros(len(a)),A_eq=np.vstack([a.T,np.ones(len(a))]),
                    b_eq=np.r_[r,1],bounds=(0,None),method="highs")
        assert fit.success

def test_cv_and_missing():
    a,b=bank_design(42)
    w=[wafer(r,100+i,sites=0)[0] for i,r in enumerate(a)]
    for met in [False,True]:
        out=evaluate(w,b[:30],42,met,draws=12)
        assert np.isfinite(out["expected_eqe"]).all()
        assert np.isfinite(out["cv"]["r2"])
        assert len(out["cv"]["single_r2"])==(7 if met else 5)
        assert len(out["cv"]["preds"])==len(w)
        assert np.all((out["near"]>=0)&(out["near"]<=1))
        if met and len(out["info"]):
            assert all(np.all(t["weight"][5:]==0) for t in out["info"])

def test_budget():
    r,h=experiment(18,sites=0,budget=1,methods=["BO-UCB","RPD hybrid"])
    assert len(r)==2 and all(x["wafers"]==26 for x in r)
    assert all(0<=x["eqe"]<=.42 for x in r)
    assert len(h)==4
