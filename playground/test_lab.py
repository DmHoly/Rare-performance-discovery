import unittest
from fastapi.testclient import TestClient
from playground.app import app

class TestLab(unittest.TestCase):
    def test_explicit_workflow(self):
        c=TestClient(app); r=c.post("/api/lab",json={"seed":200,"initial":20})
        self.assertEqual(r.status_code,200,r.text); s=r.json(); p="/api/lab/"+s["id"]
        self.assertEqual(s["counts"],dict(fabricated=20,electrical=0,physical=0))
        w=c.get(p+"/wafer/0").json()
        self.assertIsNone(w["performance"]); self.assertEqual(w["metrics"],{})
        self.assertEqual(c.post(p+"/measure",json={"ids":[0],"kind":"physical"}).status_code,409)
        self.assertEqual(c.post(p+"/train",json={}).status_code,409)
        ids=list(range(20))
        self.assertEqual(c.post(p+"/measure",json={"ids":ids,"kind":"electrical"}).status_code,200)
        self.assertEqual(c.get(p+"/wafer/0").json()["metrics"],{})
        self.assertEqual(c.post(p+"/measure",json={"ids":ids,"kind":"physical"}).status_code,200)
        self.assertEqual(len(c.get(p+"/wafer/0").json()["metrics"]),10)
        r=c.post(p+"/train",json={}); self.assertEqual(r.status_code,200,r.text)
        self.assertIsNotNone(r.json()["report"]["physical_model"])
        r=c.post(p+"/propose",json={"method":"hybrid"}); self.assertEqual(r.status_code,200,r.text)
        q=r.json()["candidates"]; self.assertEqual(len(q),4); self.assertEqual(q[0]["kind"],"RPD")
        r=c.post(p+"/fabricate",json={"recipes":[a["recipe"] for a in q],"kind":"hybrid"})
        self.assertEqual(r.status_code,200,r.text); self.assertEqual(r.json()["counts"]["fabricated"],24)
        self.assertIsNone(c.get(p+"/wafer/23").json()["performance"])
        c.post(p+"/measure",json={"ids":[23],"kind":"electrical"})
        self.assertEqual(c.post(p+"/propose",json={"method":"BO"}).status_code,409)
        self.assertEqual(c.post(p+"/train",json={}).status_code,200)
        self.assertEqual(c.post(p+"/propose",json={"method":"BO"}).status_code,200)
