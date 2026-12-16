"""Regression tests for the benchmark playground."""
import pytest
import unittest
import numpy as np
from fastapi.testclient import TestClient
from playground.app import app
class TestPlayground(unittest.TestCase):
    def test_cycle(self):
        c=TestClient(app)
        r=c.post("/api/sessions",json={"seed":200}); self.assertEqual(r.status_code,200,r.text)
        s=r.json(); p="/api/sessions/"+s["id"]
        self.assertEqual(s["wafers"],80); self.assertEqual(len(s["reference_wafer"]["performance"]),50)
        self.assertEqual(len(s["reference_wafer"]["metrics"]),10)
        r=c.post(p+"/propose",json={"method":"hybrid"}); self.assertEqual(r.status_code,200,r.text)
        pending=r.json()["pending"]; self.assertEqual(len(pending["candidates"]),4)
        for q in pending["candidates"]:
            self.assertLessEqual(np.count_nonzero(np.abs(np.array(q["recipe"])-q["base"])>1e-8),2)
        bad=[q["recipe"] for q in pending["candidates"]]; bad[0]=[2.0]*24
        self.assertEqual(c.post(p+"/fabricate",json={"recipes":bad}).status_code,422)
        self.assertEqual(c.post(p+"/fabricate",json={"recipes":[[0],[0,1]]}).status_code,422)
        self.assertEqual(c.get(p).json()["split"],0)
        r=c.post(p+"/fabricate",json={}); self.assertEqual(r.status_code,200,r.text)
        s=r.json(); self.assertEqual((s["split"],s["wafers"]),(1,84)); self.assertEqual(len(s["bo_history"]),2)
        self.assertEqual(c.get(p+"/wafer/83").status_code,200)
        self.assertEqual(c.get(p+"/export").status_code,200)
        self.assertEqual(c.post(p+"/fabricate",json={}).status_code,409)
    def test_bo_matches(self):
        c=TestClient(app); s=c.post("/api/sessions",json={"seed":201}).json(); p="/api/sessions/"+s["id"]
        self.assertEqual(c.post(p+"/propose",json={"method":"BO"}).status_code,200)
        r=c.post(p+"/fabricate",json={}); self.assertEqual(r.status_code,200,r.text)
        s=r.json(); self.assertEqual(s["history"],s["bo_history"])
    @pytest.mark.slow
    def test_reproduce_archived_seed_200(self):
        from pathlib import Path
        import pandas as pd
        c=TestClient(app)
        s=c.post("/api/sessions",json={"seed":200}).json()
        p="/api/sessions/"+s["id"]
        archived=pd.read_csv(Path(__file__).resolve().parents[1]/"benchmarks"/"rpd_gp_campaign_final.csv").query("seed==200").sort_values("split")
        for i in range(1,51):
            r=c.post(p+"/propose",json={"method":"hybrid"})
            self.assertEqual(r.status_code,200,r.text)
            r=c.post(p+"/fabricate",json={})
            self.assertEqual(r.status_code,200,r.text)
            s=r.json()
            self.assertEqual(s["wafers"],80+4*i)
        np.testing.assert_allclose([h["median"] for h in s["history"]],archived["median"],atol=1e-12,rtol=0)
        np.testing.assert_allclose([h["p98"] for h in s["history"]],archived["p98"],atol=1e-12,rtol=0)
        self.assertEqual(c.post(p+"/propose",json={"method":"hybrid"}).status_code,409)
    def test_manual_edit(self):
        c=TestClient(app)
        s=c.post("/api/sessions",json={"seed":201}).json()
        p="/api/sessions/"+s["id"]
        q=c.post(p+"/propose",json={"method":"hybrid"}).json()["pending"]["candidates"]
        recipes=[v["recipe"] for v in q]
        recipes[0]=((np.array(recipes[0])+q[0]["base"])/2).tolist()
        r=c.post(p+"/fabricate",json={"recipes":recipes})
        self.assertEqual(r.status_code,200,r.text)
        v=r.json()["logs"][0]["candidates"][0]
        self.assertTrue(v["edited"])
        self.assertIsNone(v["pred_gain"])
if __name__=="__main__": unittest.main()
