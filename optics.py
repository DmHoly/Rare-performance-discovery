"""Normal-incidence, lossless single-layer antireflection model; not RCWA."""
import numpy as np
import pandas as pd

def transmission(z,wavelength=450.,n0=1.,ns=2.4):
    z=np.asarray(z,float)
    if z.shape[-1]!=2: raise ValueError("Expected two standardized parameters")
    n=np.sqrt(n0*ns)*np.exp(.10*z[...,0])
    d=wavelength/(4*np.sqrt(n0*ns))*np.exp(.18*z[...,1])
    phase=2*np.pi*n*d/wavelength
    r01=(n0-n)/(n0+n); r12=(n-ns)/(n+ns)
    e=np.exp(2j*phase)
    r=(r01+r12*e)/(1+r01*r12*e)
    return 1-np.abs(r)**2

def optical_population(seed=42,groups=30,per_group=1000):
    rng=np.random.default_rng(seed); n=groups*per_group
    z=rng.normal(size=(n,2))
    group=np.repeat(np.arange(groups),per_group)
    z+=rng.normal(0,.15,(groups,2))[group]
    return pd.DataFrame({"index":np.sqrt(2.4)*np.exp(.10*z[:,0]),
        "thickness_nm":450/(4*np.sqrt(2.4))*np.exp(.18*z[:,1]),
        "noise":rng.normal(size=n),"wafer":group,"transmission":transmission(z)})

def loss_event(z,threshold=.80):
    return transmission(z)<threshold
