"""Step-by-step R&D sandbox. No hidden observations enter training."""
from .app import app, HERE, World, D, K, N, W, PAIRS, sample_visual
from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from threading import RLock
from uuid import uuid4
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from sklearn.metrics import r2_score, mean_squared_error

class NewLab(BaseModel):
    seed:int=Field(200,ge=0,le=1000000)
    initial:int=Field(80,ge=0,le=80)
class Fab(BaseModel):
    recipes:list[list[float]]|None=None
    kind:str="manual"
class Measure(BaseModel):
    ids:list[int]
    kind:str
class Propose(BaseModel):
    method:str="hybrid"
    reference:int|None=None

class Lab:
    def __init__(self,seed,initial):
        self.seed=seed; self.w=World(seed); self.rng=np.random.default_rng(seed+100000)
        self.id=uuid4().hex; self.lock=RLock(); self.rows=[]; self.split=0
        self.revision=0; self.trained=-1; self.models=None; self.report=None
        if initial: self.fab(self.rng.uniform(-1,1,(initial,D)), "DOE", initial=True)
    def fab(self,recipes,kind,initial=False):
        if len(self.rows)+len(recipes)>480: raise HTTPException(409,"Capacité de 480 wafers atteinte.")
        if not initial: self.split+=1
        for r in recipes:
            i=len(self.rows)
            v,py,p,ids=sample_visual(self.w,r,self.seed*100000+1000+i)
            self.rows.append(dict(id=i,split=self.split,kind=kind,r=np.array(r),p=p,v=v,py=py,ids=ids,elec=False,phys=False))
    def row(self,i):
        if not 0<=i<len(self.rows): raise HTTPException(404,"Wafer inconnu")
        return self.rows[i]
    def public(self,a,detail=False):
        d=dict(id=a["id"],split=a["split"],kind=a["kind"],electrical=a["elec"],physical=a["phys"],
               median=float(np.median(a["p"])) if a["elec"] else None,
               p98=float(np.quantile(a["p"],.98)) if a["elec"] else None)
        if detail:
            d.update(recipe=a["r"].tolist(),performance=a["p"].tolist() if a["elec"] else None,
                     hero=int(a["p"].argmax()) if a["elec"] else None,
                     metrics={int(i):v.tolist() for i,v in zip(a["ids"],a["v"])} if a["phys"] else {},
                     mean=np.average(a["v"],axis=0,weights=W).tolist() if a["phys"] else None)
        return d
    def state(self):
        seen=[a for a in self.rows if a["elec"]]
        trend=[]
        for s in sorted({a["split"] for a in seen}):
            local=[a for a in seen if a["split"]==s]; previous=[a for a in seen if a["split"]<=s]
            trend.append(dict(split=s,n=len(local),median=max(float(np.median(a["p"])) for a in local),
                p98=max(float(np.quantile(a["p"],.98)) for a in local),
                best=max(float(np.median(a["p"])) for a in previous),
                best_p98=max(float(np.quantile(a["p"],.98)) for a in previous)))
        return dict(id=self.id,seed=self.seed,split=self.split,rows=[self.public(a) for a in self.rows],
                    counts=dict(fabricated=len(self.rows),electrical=len(seen),physical=sum(a["phys"] for a in self.rows)),
                    measurements=100*sum(a["phys"] for a in self.rows),revision=self.revision,
                    trained=self.trained,report=self.report,trend=trend)
    def measure(self,ids,kind):
        if kind not in ("electrical","physical"): raise HTTPException(422,"Caractérisation inconnue.")
        rows=[self.row(i) for i in dict.fromkeys(ids)]
        if kind=="physical" and any(not a["elec"] for a in rows):
            raise HTTPException(409,"Mesure électrique nécessaire avant la métrologie ciblée.")
        key="elec" if kind=="electrical" else "phys"
        if any(not a[key] for a in rows):
            for a in rows:a[key]=True
            self.revision+=1
    def fit_physical(self,rows):
        x=np.stack([a["r"] for a in rows]); v=np.stack([a["v"] for a in rows])
        p=np.stack([a["py"] for a in rows]); means=np.average(v,axis=1,weights=W)
        sx=StandardScaler().fit(x); lm=Ridge(alpha=10).fit(sx.transform(x),means)
        z=v.reshape(-1,K); y=p.ravel(); weights=np.tile(W,len(rows)); weights/=weights.mean()
        sc=StandardScaler().fit(z,sample_weight=weights); z=sc.transform(z)
        ny=Nystroem(kernel="rbf",gamma=.05,n_components=min(128,len(z)),random_state=self.seed).fit(z)
        response=Ridge(alpha=3).fit(ny.transform(z),y,sample_weight=weights)
        return sx,lm,sc,ny,response,means
    def train(self):
        elec=[a for a in self.rows if a["elec"]]; phys=[a for a in elec if a["phys"]]
        if len(elec)<12: raise HTTPException(409,"Mesure au moins 12 wafers avant l'entraînement.")
        x=np.stack([a["r"] for a in elec]); y=np.array([np.median(a["p"]) for a in elec])
        def gp():return GaussianProcessRegressor(kernel=Matern(length_scale=3,nu=2.5)+WhiteKernel(.3),optimizer=None,normalize_y=True)
        def partition(n):
            ids=np.random.default_rng(self.seed+17).permutation(n); cut=max(2,n//5)
            return ids[cut:],ids[:cut]
        tr,te=partition(len(elec)); g=gp().fit(x[tr],y[tr]); yp=g.predict(x[te])
        def scores(a,b):return dict(r2=float(r2_score(a,b)),rmse=float(np.sqrt(mean_squared_error(a,b))))
        report=dict(electrical=len(elec),physical=len(phys),bo=scores(y[te],yp),physical_model=None,recipe_model=None)
        g=gp().fit(x,y); physical=None
        if len(phys)>=12:
            tr,te=partition(len(phys)); sx,lm,sc,ny,response,_=self.fit_physical([phys[i] for i in tr])
            test=[phys[i] for i in te]; xx=np.stack([a["r"] for a in test]); vv=np.stack([a["v"] for a in test])
            yy=np.stack([a["py"] for a in test]); report["recipe_model"]=scores(np.average(vv,axis=1,weights=W),lm.predict(sx.transform(xx)))
            report["physical_model"]=scores(yy.ravel(),response.predict(ny.transform(sc.transform(vv.reshape(-1,K)))))
            physical=self.fit_physical(phys)
        self.models=(elec,phys,g,physical); self.trained=self.revision; self.report=report
    def propose(self,method,reference):
        if method not in ("BO","RPD","hybrid"):raise HTTPException(422,"Méthode inconnue.")
        if self.models is None or self.trained!=self.revision:raise HTTPException(409,"Entraîne les modèles sur les dernières mesures.")
        elec,phys,g,physical=self.models; x=np.stack([a["r"] for a in elec]); y=np.array([np.median(a["p"]) for a in elec])
        existing=np.stack([a["r"] for a in self.rows]); out=[]; diagnostic=None
        if method!="BO":
            if physical is None:raise HTTPException(409,"RPD nécessite au moins 12 wafers caractérisés physiquement.")
            sx,lm,sc,ny,response,means=physical; xx=np.stack([a["r"] for a in phys])
            i=int(g.predict(xx).argmax()) if reference is None else next((j for j,a in enumerate(phys) if a["id"]==reference),-1)
            if i<0:raise HTTPException(422,"Le wafer de référence doit être caractérisé physiquement.")
            r=xx[i]; b=lm.coef_.T/sx.scale_[:,None]; center=lm.predict(sx.transform(r[None]))[0]
            scale=np.maximum(means.std(0),.15); B=b/scale; target=(phys[i]["v"][0]-means[i])/scale
            A=B[PAIRS]; gram=A@A.transpose(0,2,1)+.15*np.eye(2); rhs=A@target
            step=np.linalg.solve(gram,rhs[...,None])[...,0]; step*=np.minimum(1,.5/np.maximum(np.linalg.norm(step,axis=1),1e-12))[:,None]
            c=np.broadcast_to(r,(len(PAIRS),D)).copy(); c[np.arange(len(c))[:,None],PAIRS]+=step
            c=np.unique(np.clip(c,-1,1),axis=0); c=c[cdist(c,existing).min(1)>1e-7]
            if not len(c):raise HTTPException(409,"Aucune nouvelle recette RPD accessible.")
            delta=(c-r)@b
            pred=lambda z:response.predict(ny.transform(sc.transform(z)))
            gain=pred(center+delta)-pred(center[None])[0]
            for j in np.argsort(gain)[::-1]:
                if any(np.linalg.norm(c[j]-np.array(q["recipe"]))<.1 for q in out):continue
                out.append(dict(kind="RPD",recipe=c[j].tolist(),anchor=phys[i]["id"],gain=float(gain[j])))
                if diagnostic is None:diagnostic=dict(reference=phys[i]["id"],target=(phys[i]["v"][0]-means[i]).tolist(),predicted=delta[j].tolist())
                if len(out)==(4 if method=="RPD" else 1):break
            if method=="RPD" and len(out)<4:raise HTTPException(409,"Moins de quatre propositions RPD distinctes. Essaie le mode hybride.")
        if len(out)<4:
            base=x[np.argsort(y)[-5:]]; n=1024; c=base[self.rng.integers(len(base),size=n)].copy()
            i=self.rng.integers(D,size=n); j=(i+self.rng.integers(1,D,size=n))%D
            radius=self.rng.choice([.25,.5,1,2],size=n); ang=self.rng.uniform(0,2*np.pi,n)
            c[np.arange(n),i]+=radius*np.cos(ang); c[np.arange(n),j]+=radius*np.sin(ang)
            c=np.unique(np.clip(c,-1,1),axis=0); c=c[cdist(c,existing).min(1)>1e-7]
            mu,sd=g.predict(c,return_std=True)
            sd=np.sqrt(np.maximum(sd**2-.3*max(y.std(),1e-6)**2,1e-12))
            best=g.predict(x).max(); z=(mu-best)/sd; ei=(mu-best)*ndtr(z)+sd*np.exp(-z*z/2)/np.sqrt(2*np.pi)
            for _ in range(4-len(out)):
                for q in out:ei[np.linalg.norm(c-np.array(q["recipe"]),axis=1)<.15]=-np.inf
                if not np.isfinite(ei).any():raise HTTPException(409,"Pas assez de nouvelles recettes.")
                j=int(ei.argmax()); out.append(dict(kind="BO",recipe=c[j].tolist(),anchor=None,gain=float(mu[j]-best)))
        return dict(candidates=out,diagnostic=diagnostic)

labs={}; lock=RLock()
def get(sid):
    with lock:
        if sid not in labs:raise HTTPException(404,"Campagne expirée.")
        return labs[sid]
@app.get("/lab")
def lab_page():return FileResponse(HERE/"lab.html")
@app.post("/api/lab")
def lab_new(req:NewLab):
    a=Lab(req.seed,req.initial)
    with lock:
        if len(labs)>=8:labs.pop(next(iter(labs)))
        labs[a.id]=a
    return a.state()
@app.get("/api/lab/{sid}")
def lab_state(sid:str):
    a=get(sid)
    with a.lock:return a.state()
@app.get("/api/lab/{sid}/wafer/{i}")
def lab_wafer(sid:str,i:int):
    a=get(sid)
    with a.lock:return a.public(a.row(i),True)
@app.post("/api/lab/{sid}/fabricate")
def lab_fab(sid:str,req:Fab):
    a=get(sid)
    with a.lock:
        if req.recipes is None:r=a.rng.uniform(-1,1,(4,D))
        else:
            if len(req.recipes)!=4 or any(len(q)!=D for q in req.recipes):raise HTTPException(422,"Quatre recettes de 24 paramètres requises.")
            r=np.asarray(req.recipes)
        if not np.isfinite(r).all() or (abs(r)>1).any():raise HTTPException(422,"Paramètres finis dans [-1,1].")
        a.fab(r,req.kind if req.recipes is not None else "random");return a.state()
@app.post("/api/lab/{sid}/measure")
def lab_measure(sid:str,req:Measure):
    a=get(sid)
    with a.lock:a.measure(req.ids,req.kind);return a.state()
@app.post("/api/lab/{sid}/train")
def lab_train(sid:str):
    a=get(sid)
    with a.lock:a.train();return a.state()
@app.post("/api/lab/{sid}/propose")
def lab_propose(sid:str,req:Propose):
    a=get(sid)
    with a.lock:return a.propose(req.method,req.reference)
