"""Recompute V5 paired results and plot confirmed trajectories (no oracle in optimizer)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--step-initial',default='step_v5.csv')
    p.add_argument('--step-validation',default='step_v5_validation.csv')
    p.add_argument('--bo-initial',default='bo_initial.csv')
    p.add_argument('--bo-validation',default='bo_validation_v5.csv')
    p.add_argument('--out',default='results_v5_summary')
    args=p.parse_args()
    a=pd.concat([pd.read_csv(args.step_initial),pd.read_csv(args.step_validation)])
    a=a[a.method.isin(['rpd_05','direct_05'])]
    b=pd.concat([pd.read_csv(args.bo_initial),pd.read_csv(args.bo_validation)])
    b=b[(b.scenario=='sparse')&b.method.isin(['bo_ei','bo_ucb'])]
    d=pd.concat([a,b],ignore_index=True)
    assert not d.duplicated(['seed','method','wafers']).any()
    z=d[d.wafers==56].pivot(index='seed',columns='method',values='confirmed_mean')
    assert z.shape==(40,4) and z.notna().all().all()
    print(z.mean())
    for method in ['direct_05','bo_ei','bo_ucb']:
        v=z.rpd_05-z[method]
        ci=t.interval(.95,len(v)-1,loc=v.mean(),scale=v.std(ddof=1)/np.sqrt(len(v)))
        print(method,'paired difference',v.mean(),'95% CI',ci,'wins',(v>0).sum())
    a=d.pivot(index=['seed','wafers'],columns='method',values='confirmed_mean')
    assert a.notna().all().all()
    delta=a-a.xs(32,level='wafers').reindex(a.index.get_level_values('seed')).set_axis(a.index)
    for method in delta:
        crossing=delta[method].groupby('wafers').mean()
        hit=crossing.index[crossing>=.02]
        by40=(delta.loc[(slice(None),slice(32,40)),method].groupby('seed').max()>=.02).sum()
        print(method,'first mean crossing',int(hit[0]) if len(hit) else 'not reached','campaign hits by 40',by40)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    for col in ['confirmed_mean','confirmed_median','confirmed_hero']:
        fig,ax=plt.subplots(figsize=(8,5))
        for method,s in d.groupby('method'):
            stats=s.groupby('wafers')[col].agg(['mean','std','count'])
            se=stats['std']/np.sqrt(stats['count'])
            ax.plot(stats.index,stats['mean'],label=method)
            ax.fill_between(stats.index,stats['mean']-se,stats['mean']+se,alpha=.15)
        ax.set(xlabel='Optimization wafers (confirmation excluded)',ylabel=col)
        ax.legend(); fig.tight_layout(); fig.savefig(out/(col+'.png'),dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for method in delta:
        curve=delta[method].groupby('wafers').mean()
        ax.plot(curve.index,curve,label=method)
    ax.axhline(.02,linestyle='--',label='Exploratory target')
    ax.set(xlabel='Optimization wafers',ylabel='Mean confirmed improvement vs DOE')
    ax.legend(); fig.tight_layout(); fig.savefig(out/'time_to_target.png',dpi=150); plt.close(fig)
    z.to_csv(out/'paired_final.csv')
if __name__=='__main__': main()
