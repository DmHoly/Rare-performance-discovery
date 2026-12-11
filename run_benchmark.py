"""Repeated synthetic and optical experiments; no validation tuning."""
import json
import numpy as np
import pandas as pd
from rpd import synthetic,FEATURES
from discovery import analyze
from optics import optical_population
from adaptive import adaptive_is

def benchmark(seeds=(42,43,44)):
    rows=[]
    for seed in seeds:
        for scenario in ("planted","null","confounded","optical"):
            if scenario=="optical":
                df=optical_population(seed); features=["index","thickness_nm","noise"]; target="transmission"
            else:
                df=synthetic(seed); features=FEATURES; target="eqe"
                rng=np.random.default_rng(seed+1000)
                if scenario=="null": df[target]=rng.normal(size=len(df))
                if scenario=="confounded":
                    offsets=rng.normal(size=df.wafer.nunique())
                    df[target]=offsets[df.wafer]+rng.normal(0,.3,len(df))
                    df["diameter_nm"]=150+12*offsets[df.wafer]+rng.normal(size=len(df))
            r=analyze(df,features,target,"wafer",depth=2,seed=seed,draws=500)
            top=r["report"].iloc[0].to_dict() if not r["report"].empty else {}
            rows.append({"seed":seed,"scenario":scenario,"prevalence":r["test_prevalence"],**top})
    return pd.DataFrame(rows)

if __name__=="__main__":
    print(benchmark().to_string(index=False))
    print(json.dumps(adaptive_is(),indent=2))
