"""Local interactive RPD V6 simulator. Run from repo root: uvicorn playground.app:app."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from rpd_hero_filter import World, D, K, N, DOE, PAIRS, W, kernel, bo
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cho_factor, cho_solve
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from threading import RLock
from uuid import uuid4
import csv
import io
from fastapi.responses import Response

HERE = Path(__file__).resolve().parent
app = FastAPI(title="RPD V6 Playground", version="1.0")
sessions = {}
guard = RLock()

def sample_visual(w, r, seed):
    """Same random draws and metrology policy as sample_extended; retain positions."""
    g = np.random.default_rng(seed)
    m = w.nominal(r) + .55*(.65*(w.spatial@g.normal(size=(N,K))@w.mix)+.35*g.normal(size=(N,K))) + .35*g.normal(size=K)
    y = w.perf(m)+.2*g.normal(size=N)+.05*g.normal(size=N)
    v = m+.15*g.normal(size=(N,K))
    order = np.argsort(y)
    ids = np.r_[order[-1],g.choice(order[-5:-1],1,replace=False),g.choice(order[:5],2,replace=False),g.choice(order[5:-5],6,replace=False)]
    return v[ids], y[ids], y, ids

class Arm:
    def __init__(self, world, seed, initial):
        self.w, self.seed = world, seed
        self.x = initial.copy()
        self.g = np.random.default_rng(seed+200000)
        self.v,self.py,self.p,self.ids = map(np.stack,zip(*[sample_visual(world,r,seed*100000+1000+i) for i,r in enumerate(initial)]))
        self.vals = np.array([world.confirm(r) for r in initial])
        self.history = [self.snapshot()]
    def snapshot(self):
        j = self.vals[:,0].argmax()
        i = np.median(self.p,axis=1).argmax()
        return dict(median=float(self.vals[j,0]),p98=float(self.vals[j,1]),measured=float(np.median(self.p[i])),measured_p98=float(np.quantile(self.p[i],.98)))
    def reference(self):
        y=np.median(self.p,axis=1)
        k=kernel(self.x,self.x)
        L=cho_factor(k+.3*np.eye(len(self.x)),lower=True,check_finite=False)
        return int((k@cho_solve(L,y-y.mean(),check_finite=False)).argmax())
    def proposals(self, method):
        x,v,py,p=self.x,self.v,self.py,self.p
        y=np.median(p,axis=1); i=self.reference(); r=x[i]
        if method=="BO":
            candidates=bo(x,y,self.g,4,[])
            return i, [dict(kind="BO",recipe=q.tolist(),anchor=self.anchor(q),pred_gain=None) for q in candidates], None
        # Same V6 recipe proposal as benchmarks/rpd_gp_campaign.py.
        means=np.average(v,axis=1,weights=W)
        sx=StandardScaler().fit(x)
        lm=Ridge(alpha=10).fit(sx.transform(x),means)
        b=lm.coef_.T/sx.scale_[:,None]
        center=lm.predict(sx.transform(r[None,:]))[0]
        scale=np.maximum(means.std(0),.15); B=b/scale
        target=(v[i,0]-means[i])/scale
        A=B[PAIRS]; gram=A@A.transpose(0,2,1)+.15*np.eye(2); rhs=A@target
        steps2=np.linalg.solve(gram,rhs[...,None])[...,0]
        steps2*=np.minimum(1,.5/np.maximum(np.linalg.norm(steps2,axis=1),1e-12))[:,None]
        c=np.broadcast_to(r,(len(PAIRS),D)).copy()
        c[np.arange(len(c))[:,None],PAIRS]+=steps2
        c=np.clip(c,-1,1); c=c[cdist(c,x).min(1)>1e-7]
        if not len(c):
            raise ValueError("Aucune nouvelle recette RPD accessible.")
        mask=np.arange(len(x))!=i
        X=v[mask].reshape(-1,K); Y=py[mask].ravel()
        weights=np.tile(W,mask.sum()); weights=weights/weights.mean()
        sc=StandardScaler().fit(X,sample_weight=weights); Z=sc.transform(X)
        ny=Nystroem(kernel="rbf",gamma=.05,n_components=128,random_state=self.seed).fit(Z)
        gp=Ridge(alpha=3).fit(ny.transform(Z),Y,sample_weight=weights)
        def pred(q): return gp.predict(ny.transform(sc.transform(q)))
        delta=(c-r)@b
        pg=pred(center+delta)-pred(center[None,:])[0]; j=int(pg.argmax()); q=c[j]
        diagnostics=dict(wafer_mean=means[i].tolist(),hero=v[i,0].tolist(),delta_target=(v[i,0]-means[i]).tolist(),delta_pred=delta[j].tolist(),candidate_count=len(c),target_distance=float(np.linalg.norm(target)),remaining_distance=float(np.linalg.norm(delta[j]/scale-target)))
        result=[dict(kind="RPD",recipe=q.tolist(),anchor=i,pred_gain=float(pg[j]))]
        result.extend(dict(kind="BO",recipe=z.tolist(),anchor=self.anchor(z),pred_gain=None) for z in bo(x,y,self.g,3,[q]))
        return i,result,diagnostics
    def anchor(self,q):
        # A BO candidate is generated from one of the five best measured wafers.
        ids=np.argsort(np.median(self.p,axis=1))[-5:]
        return int(min(ids,key=lambda i:(np.count_nonzero(abs(self.x[i]-q)>1e-8),np.linalg.norm(self.x[i]-q))))
    def append(self,recipes):
        recipes=np.asarray(recipes,dtype=float)
        n=len(self.x)
        v,py,p,ids=map(np.stack,zip(*[sample_visual(self.w,r,self.seed*100000+1000+n+j) for j,r in enumerate(recipes)]))
        vals=np.array([self.w.confirm(r) for r in recipes])
        self.x=np.vstack((self.x,recipes)); self.v=np.concatenate((self.v,v)); self.py=np.concatenate((self.py,py)); self.p=np.concatenate((self.p,p)); self.ids=np.concatenate((self.ids,ids)); self.vals=np.vstack((self.vals,vals))
        self.history.append(self.snapshot())
    def wafer(self,i):
        if i<0 or i>=len(self.x): raise HTTPException(404,"Wafer inconnu")
        observed={int(j):self.v[i,k].tolist() for k,j in enumerate(self.ids[i])}
        return dict(index=i,recipe=self.x[i].tolist(),performance=self.p[i].tolist(),median=float(np.median(self.p[i])),p98=float(np.quantile(self.p[i],.98)),hero=int(self.p[i].argmax()),metrics=observed,weighted_mean=np.average(self.v[i],axis=0,weights=W).tolist(),split=max(0,(i-DOE)//4+1))

class Session:
    def __init__(self,seed):
        self.id=uuid4().hex; self.seed=seed; self.lock=RLock()
        world=World(seed)
        initial=np.random.default_rng(seed+100000).uniform(-1,1,(DOE,D))
        self.main=Arm(world,seed,initial); self.bo=Arm(world,seed,initial)
        self.pending=None; self.logs=[]
    def state(self):
        a=self.main; i=a.reference()
        y=np.median(a.p,axis=1)
        return dict(id=self.id,seed=self.seed,split=len(a.history)-1,wafers=len(a.x),reference=i,measured_best=int(y.argmax()),reference_wafer=a.wafer(i),history=a.history,bo_history=self.bo.history,pending=self.pending,logs=self.logs,wafer_list=[dict(index=j,median=float(z),split=max(0,(j-DOE)//4+1)) for j,z in enumerate(y)])
    def propose(self,method):
        if len(self.main.history)>50: raise HTTPException(409,"50 splits terminés.")
        if self.pending:
            if self.pending["method"]!=method: raise HTTPException(409,"Un split est déjà préparé. Fabrique-le ou réinitialise la session.")
            return self.state()
        i,c,d=self.main.proposals(method)
        for item in c:
            item["base"]=self.main.x[item["anchor"]].tolist()
        self.pending=dict(method=method,reference=i,candidates=c,diagnostics=d)
        return self.state()
    def fabricate(self,edited):
        if not self.pending: raise HTTPException(409,"Prépare d'abord un split.")
        items=self.pending["candidates"]
        if edited is not None and (len(edited)!=4 or any(len(r)!=D for r in edited)):
            raise HTTPException(422,"4 recettes de 24 valeurs sont requises.")
        recipes=np.asarray(edited if edited is not None else [q["recipe"] for q in items],dtype=float)
        if recipes.shape!=(4,D) or not np.isfinite(recipes).all() or (abs(recipes)>1+1e-9).any():
            raise HTTPException(422,"4 recettes de 24 valeurs finies dans [-1,1] sont requises.")
        for r,item in zip(recipes,items):
            d=r-self.main.x[item["anchor"]]
            if np.count_nonzero(abs(d)>1e-8)>2 or np.linalg.norm(d)>(.5 if item["kind"]=="RPD" else 2)+1e-8:
                raise HTTPException(422,"Chaque recette doit modifier au plus 2 paramètres, norme max 0,5 (RPD) ou 2 (BO).")
        if any(np.linalg.norm(recipes[i]-recipes[j])<1e-8 for i in range(4) for j in range(i)):
            raise HTTPException(422,"Les quatre recettes doivent être distinctes.")
        _,base,_=self.bo.proposals("BO")
        n=len(self.main.x); anchor=self.pending["reference"]
        observed_anchor=float(np.median(self.main.p[anchor]))
        self.main.append(recipes); self.bo.append([q["recipe"] for q in base])
        self.logs.append(dict(split=len(self.main.history)-1,method=self.pending["method"],reference=anchor,reference_median=observed_anchor,candidates=[dict(kind=item["kind"],wafer=n+j,edited=bool(np.linalg.norm(recipes[j]-item["recipe"])>1e-8),pred_gain=None if np.linalg.norm(recipes[j]-item["recipe"])>1e-8 else item["pred_gain"],observed_median=float(np.median(self.main.p[n+j])),observed_p98=float(np.quantile(self.main.p[n+j],.98))) for j,item in enumerate(items)]))
        self.pending=None
        return self.state()

class ResetRequest(BaseModel):
    seed:int=Field(default=200,ge=0,le=1000000)
class ProposeRequest(BaseModel):
    method:str="hybrid"
class FabricateRequest(BaseModel):
    recipes:list[list[float]]|None=None

def session(sid):
    with guard:
        if sid not in sessions: raise HTTPException(404,"Session expirée : initialise une nouvelle campagne.")
        return sessions[sid]

@app.get("/")
def index(): return FileResponse(HERE/"index.html")
@app.post("/api/sessions")
def reset(req:ResetRequest):
    s=Session(req.seed)
    with guard:
        if len(sessions)>=12: sessions.pop(next(iter(sessions)))
        sessions[s.id]=s
    return s.state()
@app.get("/api/sessions/{sid}")
def get_state(sid:str):
    s=session(sid)
    with s.lock: return s.state()
@app.post("/api/sessions/{sid}/propose")
def propose_split(sid:str,req:ProposeRequest):
    if req.method not in ("hybrid","BO"): raise HTTPException(422,"Méthode inconnue.")
    s=session(sid)
    with s.lock: return s.propose(req.method)
@app.post("/api/sessions/{sid}/fabricate")
def fabricate_split(sid:str,req:FabricateRequest):
    s=session(sid)
    with s.lock: return s.fabricate(req.recipes)
@app.get("/api/sessions/{sid}/wafer/{i}")
def get_wafer(sid:str,i:int):
    s=session(sid)
    with s.lock: return s.main.wafer(i)
@app.get("/api/sessions/{sid}/export")
def export(sid:str):
    s=session(sid)
    with s.lock:
        out=io.StringIO(); w=csv.writer(out); w.writerow(["split","arm","confirmed_median","confirmed_p98","measured_best_median","measured_p98"])
        for name,arm in (("interactive",s.main),("BO",s.bo)):
            for i,a in enumerate(arm.history): w.writerow([i,name,a["median"],a["p98"],a["measured"],a["measured_p98"]])
        return Response(out.getvalue(),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=rpd_session_"+sid[:8]+".csv"})

# Register the explicit, staged R&D lab on the existing FastAPI server.
from . import lab  # noqa: E402,F401
