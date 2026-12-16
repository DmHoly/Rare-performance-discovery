import numpy as np
from rpd import synthetic, discover, apply_rule, run, scores

def test_score():
    s=scores(np.array([1,1,0,0],bool),np.array([1,0,0,0],bool))
    assert s['lift']==2 and s['recall']==1

def test_discovery():
    df,report,threshold=run()
    assert len(df)==30000 and report.iloc[0]['lift']>5
    assert report.rule.str.contains('diameter_nm').any()
    assert report.rule.str.contains('active_nm').any()
