"""Run: python -m unittest playground.test_app"""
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
if __name__=="__main__": unittest.main()
