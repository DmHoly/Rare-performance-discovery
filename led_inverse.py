"""V3 electro-optical LED benchmark. Synthetic coefficients, not calibrated TCAD."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import qmc, rankdata
from scipy.special import ndtr
from sklearn.linear_model import Ridge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.preprocessing import PolynomialFeatures

RECIPE=["temperature","In_flux","QW_time","doping","passivation","contact_anneal"]
# log10 A, B, C, area Rs, area Rsh, active ideality proxy, parasitic ideality, log10 J0
M=np.array([[.26,.12,.08,0,-.52,0],[-.10,.28,-.35,0,.08,0],
 [0,.28,.18,0,0,0],[0,0,0,-.43,0,-.55],[0,0,0,.18,.52,.12],
 [.12,-.15,.20,-.18,0,0],[0,0,0,-.15,.15,0],[.15,0,0,.15,-.35,.10]])
D=np.array([0.,0.,0.,0.,1.,0.])
JGRID=np.geomspace(1e-4,120.,14)
q=1.602176634e-19
d=9e-7 # cm, total active thickness
VT=.025852 # V, 300 K
JREF=20. # A/cm2 active current for intrinsic IQE measurement
axis=np.linspace(-1,1,17)
xx,yy=np.meshgrid(axis,axis)
XY=np.column_stack([xx.ravel(),yy.ravel()])
XY=XY[(XY**2).sum(1)<=1]
F_NAMES=[f"V(J={j:.4g})" for j in JGRID]+["log10 reverse |J|","metrology_1","metrology_2"]
NIV=len(JGRID)+1

def coefficients(z):
    z=np.asarray(z)
    base=np.array([7.65,-11.,-29.5,-2.1,4.7,0.,0.,-23.])
    p=base+np.clip(z,-3,3)
    A,B,C,Rs,Rsh=10**p[...,:5].T
    m=np.clip(2.+.35*z[...,5],1.2,3.)
    n=np.clip(2.2+.4*z[...,6],1.2,4.)
    j0=10**p[...,7]
    return A,B,C,Rs,Rsh,m,n,j0

def led(z):
    """IV in A/cm2 vs V; Rs and Rsh in ohm cm2. IQE at fixed active J.
    N(Vj) is a phenomenological quasi-Fermi splitting relation.
    All ABC channels enter the same active branch; parallel leakage is separate.
    """
    A,B,C,Rs,Rsh,m,n,j0=coefficients(z)
    A,B,C,Rs,Rsh,m,n,j0=[v[:,None] for v in (A,B,C,Rs,Rsh,m,n,j0)]
    def branches(v):
        N=1e18*np.exp(np.clip((v-2.65)/(m*VT),-90,35))
        Ne=1e18*np.exp(-2.65/(m*VT))
        Ja=q*d*(A*(N-Ne)+B*(N*N-Ne*Ne)+C*(N**3-Ne**3))
        Jp=j0*np.expm1(np.clip(v/(n*VT),-90,70))+v/Rsh
        return Ja,Jp
    # Invert monotonically increasing forward current with bisection.
    lo=np.zeros((len(z),len(JGRID))); hi=np.full_like(lo,4.5)
    for _ in range(32):
        v=(lo+hi)/2
        ja,jp=branches(v)
        mask=ja+jp<JGRID
        lo=np.where(mask,v,lo); hi=np.where(mask,hi,v)
    v=(lo+hi)/2
    iv=v+Rs*JGRID
    lo=np.full((len(z),1),-.5); hi=np.zeros_like(lo)
    for _ in range(32):
        v=(lo+hi)/2; ja,jp=branches(v)
        mask=v+Rs*(ja+jp)<-.5
        lo=np.where(mask,v,lo); hi=np.where(mask,hi,v)
    ja,jp=branches((lo+hi)/2)
    reverse=np.log10(np.maximum(np.abs(ja+jp),1e-30))
    # Solve carrier balance at fixed active current, independently of shunt.
    lo=np.zeros((len(z),1)); hi=np.full_like(lo,1e20)
    for _ in range(38):
        N=(lo+hi)/2
        mask=q*d*(A*N+B*N*N+C*N**3)<JREF
        lo=np.where(mask,N,lo); hi=np.where(mask,hi,N)
    N=(lo+hi)/2
    iqe=(q*d*B*N*N/JREF).ravel()
    v=2.65+m*VT*np.log(N/1e18); ja,jp=branches(v)
    injection=(JREF/(JREF+jp)).ravel()
    return np.column_stack([iv,reverse]),iqe,injection

def disk(rng,n):
    theta=rng.uniform(0,2*np.pi,n); r=np.sqrt(rng.random(n))
    return np.column_stack([r*np.cos(theta),r*np.sin(theta)])

def make_wafer(recipe,seed,sites=12,missing=.2,noise=.32,hero_mode="mixed"):
    """Observations and separate oracle. Exactly one recipe per wafer.
    Two rare local patches: recipe-aligned process perturbation, and a
    recipe-independent favorable defect fluctuation. Labels never enter fits.
    """
    rng=np.random.default_rng(seed); recipe=np.asarray(recipe,float)
    if recipe.shape!=(6,) or np.any(abs(recipe)>1+1e-9): raise ValueError("recipe")
    offset=rng.normal(0,noise,8)
    spatial=rng.normal(size=(5,8))*np.array([.22,.19,.19,.10,.10])[:,None]
    centers=disk(rng,2)
    # Independent random patch occurrence, widths; action patch has M @ D direction.
    present=rng.random(2)<.85
    if hero_mode=="action": present[1]=False
    if hero_mode=="hidden": present[0]=False
    if hero_mode=="none": present[:]=False
    amplitude=rng.uniform(.9,1.35,2)*present
    def latent(p):
        x,y=p.T
        basis=np.column_stack([x*x+y*y-.5,x,y,np.sin(np.pi*x),np.sin(np.pi*y)])
        patches=np.exp(-cdist(p,centers,"sqeuclidean")/(2*.14**2))*amplitude
        base=.55*recipe@M.T+offset+basis@spatial
        a=patches[:,0,None]*(M@D)[None,:]*1.65
        # Hidden defect fluctuation: chiefly reduces SRH, may mimic process effects.
        h=patches[:,1,None]*np.array([-.91,0,0,0,0,0,0,0])
        return base,a,h
    base,a,h=latent(XY); z=base+a+h
    iv,y,inj=led(z)
    met=[]
    # Two distinct proxy channels measured at independent positions, not ABC truth.
    # Proxies correlate with local material/process state but include independent noise.
    for j in range(2):
        p=disk(rng,sites) if sites and rng.random()>=missing else np.empty((0,2))
        u,aa,hh=latent(p); u=u+aa+hh
        value=(u[:,1]-.3*u[:,2] if j==0 else .7*u[:,4]-.2*u[:,0])+rng.normal(0,.12,len(p))
        met.append((p,value))
    ivnoise=np.r_[np.full(len(JGRID),.004),.06]
    obs=dict(recipe=recipe.copy(),xy=XY.copy(),iv=iv+rng.normal(size=iv.shape)*ivnoise,
             y=np.clip(y+rng.normal(0,.003,len(y)),0,1),
             y2=np.clip(y+rng.normal(0,.003,len(y)),0,1),met=met)
    oracle=dict(iqe=y,injection=inj,iv=iv,action_strength=np.linalg.norm(a,axis=1),
                hidden_strength=np.linalg.norm(h,axis=1),base=base,a=a,h=h)
    return obs,oracle

def reconstruct(w,length=.35):
    xy=w["xy"]; mu=[]; sd=[]
    for p,v in w["met"]:
        if not len(v):
            mu.append(np.full(len(xy),np.nan)); sd.append(np.full(len(xy),np.inf)); continue
        K=np.exp(-cdist(p,p,"sqeuclidean")/(2*length**2))
        cross=np.exp(-cdist(xy,p,"sqeuclidean")/(2*length**2))
        # Fixed conservative GP prior; fitted interpolation is not direct measurement.
        L=np.linalg.cholesky(K+.12**2*np.eye(len(p)))
        mean=v.mean()+cross@np.linalg.solve(L.T,np.linalg.solve(L,v-v.mean()))
        var=np.maximum(1-(np.linalg.solve(L,cross.T)**2).sum(0),0)
        mu.append(mean); sd.append(np.sqrt(var))
    return np.column_stack(mu),np.column_stack(sd)

def observe(recipe,seed,**kw):
    w,o=make_wafer(recipe,seed,**kw)
    w["mu"],w["sd"]=reconstruct(w)
    return w,o

def signatures(w):
    return np.column_stack([w["iv"],w["mu"]])

def heroes(w):
    y=w["y"]; y2=w["y2"]
    return (y>=np.quantile(y,.95))&(y2>=np.quantile(y2,.90)),(y>=np.quantile(y,.25))&(y<=np.quantile(y,.75))

def groups(wafers):
    r=np.array([w["recipe"] for w in wafers])
    y=np.array([((w["y"]+w["y2"])/2).mean() for w in wafers])
    unique,idx=np.unique(r,axis=0,return_inverse=True)
    by=[y[idx==i] for i in range(len(unique))]
    n=np.array([len(g) for g in by]); means=np.array([g.mean() for g in by])
    var=sum(((g-g.mean())**2).sum() for g in by)/max(1,sum(n-1))
    return unique,means,n,max(var,1e-9)

def mean_signature(w):
    # Raw measurement averages, never treat interpolated devices as independent samples.
    return np.r_[w["iv"].mean(0),[v.mean() if len(v) else np.nan for _,v in w["met"]]]

def fit_map(wafers):
    """Recipe-blocked forward map; per-feature reliability from held-out recipes.
    Weight each distinct recipe once; noise scale from wafer repeats and local spread.
    Linear interpolation surrogate, no extrapolated local recipe claim.
    """
    r=np.array([w["recipe"] for w in wafers]); f=np.array([mean_signature(w) for w in wafers])
    ur,idx=np.unique(r,axis=0,return_inverse=True)
    p=f.shape[1]; coef=np.zeros((p,6)); scales=np.ones(p); reliability=np.zeros(p)
    for j in range(p):
        vals=[]; rr=[]; residual=[]
        for i,u in enumerate(ur):
            v=f[(idx==i)&np.isfinite(f[:,j]),j]
            if len(v):
                vals.append(v.mean()); rr.append(u); residual.extend(v-v.mean())
        if len(vals)<7: continue
        x=np.array(rr); y=np.array(vals); residual=np.asarray(residual)
        local=np.array([np.nanstd(w["iv"][:,j]) if j<NIV else np.std(w["met"][j-NIV][1])
                        for w in wafers if j<NIV or len(w["met"][j-NIV][1])])
        floor=.005 if j<len(JGRID) else .06
        scales[j]=max(floor,np.sqrt(np.mean(residual**2)+np.median(local)**2))
        mod=Ridge(alpha=1.5).fit(x,y); coef[j]=mod.coef_
        pred=[]; null=[]
        for i in range(len(y)):
            use=np.arange(len(y))!=i
            pred.append(Ridge(alpha=1.5).fit(x[use],y[use]).predict(x[i:i+1])[0])
            null.append(y[use].mean())
        gain=1-np.mean((y-pred)**2)/max(np.mean((y-null)**2),1e-12)
        reliability[j]=max(0.,min(1.,gain))
    return coef,scales,reliability

def hero_inverse(wafers,candidates,max_step=1.6,query_wafers=None):
    """Candidate-level evidence and per-hero diagnostic, using no oracle.
    Inverse residual is relative to same-wafer controls. Candidate set is
    explicitly interpolated in the convex hull of initial measured recipes.
    """
    J,s,rel=fit_map(wafers)
    votes=[]; records=[]
    # Avoid counting densely sampled IV as independent evidence.
    weights0=np.r_[np.full(NIV,1/NIV),.5,.5]*rel
    for wi,w in enumerate(wafers if query_wafers is None else query_wafers):
        h,c=heroes(w)
        if not h.any() or not c.any(): continue
        feat=signatures(w)
        center=np.array([np.median(feat[c,j][np.isfinite(feat[c,j])])
                       if np.isfinite(feat[c,j]).any() else np.nan for j in range(feat.shape[1])])
        idx=np.flatnonzero(h)
        target=(feat[idx]-center)/s
        finite=np.isfinite(target); target=np.nan_to_num(target,nan=0.)
        unc=np.column_stack([np.zeros((len(idx),NIV)),w["sd"][idx]])/s
        weights=weights0[None,:]*finite/(1+unc**2)
        shift=candidates-w["recipe"]
        delta=shift@J.T/s
        # weighted residual reduction minus a small dimensionless trust penalty
        total=(weights*target**2).sum(1)
        improvement=2*(weights*target)@delta.T-weights@(delta**2).T
        improvement-=.015*(shift**2).sum(1)
        improvement[:,np.linalg.norm(shift,axis=1)>max_step]=-np.inf
        safe=np.where(np.isfinite(improvement),improvement,0)
        score=np.clip(safe/np.maximum(total[:,None],1e-9),0,1)
        chosen=score.argmax(1); action=score.max(1)
        # Abstain when the cross-validated map contains insufficient signal.
        usable=(total>.015)&(action>.35)&(weights.sum(1)>.04)
        votes.append((score*usable[:,None]).mean(0))
        for k,di in enumerate(idx):
            records.append(dict(wafer=wi,device=int(di),score=float(action[k]),
                 accepted=bool(usable[k]),candidate=int(chosen[k]),
                 residual=float(max(0,1-action[k])),delta_recipe=shift[chosen[k]].copy()))
    return (np.mean(votes,axis=0) if votes else np.zeros(len(candidates))),records

def all_device_trend(wafers,candidates):
    """Information-matched comparator: continuous local IQE contrasts, no hero selection."""
    J,s,rel=fit_map(wafers); x=[]; y=[]
    for w in wafers:
        f=signatures(w)
        center=np.array([np.mean(f[:,j][np.isfinite(f[:,j])]) if np.isfinite(f[:,j]).any()
                         else 0 for j in range(f.shape[1])])
        z=np.nan_to_num((f-center)/s,nan=0.)
        z[:,NIV:]/=1+np.nan_to_num(w["sd"],posinf=1e6)**2
        x.append(z*np.sqrt(rel)); v=(w["y"]+w["y2"])/2; y.append(v-v.mean())
    model=Ridge(alpha=10.,fit_intercept=False).fit(np.concatenate(x),np.concatenate(y))
    return (candidates@J.T/s*np.sqrt(rel))@model.coef_

def design(seed):
    anchor=2*qmc.Sobol(6,scramble=True,seed=seed).random_base2(4)-1
    # 16 initial recipes would be expensive: retain 12, 2 wafers each.
    anchor=anchor[:12]; rng=np.random.default_rng(seed+123)
    # Candidates lie inside the convex hull of the initial DOE: bounded interpolation.
    pairs=rng.integers(len(anchor),size=(192,2)); t=rng.uniform(.15,.85,(192,1))
    bank=np.unique(np.vstack([anchor,t*anchor[pairs[:,0]]+(1-t)*anchor[pairs[:,1]]]),axis=0)
    return anchor,bank

METHODS=["Random","Response surface","BO-EI","BO-UCB","BO-IV-all","RPD inverse"]
def choose(wafers,bank,method,seed):
    r,y,n,var=groups(wafers)
    unused=np.min(cdist(bank,r),axis=1)>1e-8
    if method=="Random":
        return int(np.random.default_rng(seed).choice(np.flatnonzero(unused)))
    if method=="Response surface":
        poly=PolynomialFeatures(2,include_bias=False)
        model=Ridge(alpha=2.).fit(poly.fit_transform(r),y,sample_weight=n)
        score=model.predict(poly.transform(bank))
    else:
        scale=max(np.std(y),.005)
        gp=GaussianProcessRegressor(kernel=Matern(length_scale=np.ones(6),nu=2.5),
             optimizer=None,normalize_y=False,alpha=var/(n*scale**2)+1e-7)
        gp.fit(r,(y-y.mean())/scale)
        m,sd=gp.predict(bank,return_std=True)
        if method=="BO-EI":
            gain=m-gp.predict(r).max()-.01
            z=gain/np.maximum(sd,1e-12)
            score=gain*ndtr(z)+sd*np.exp(-z*z/2)/np.sqrt(2*np.pi)
        else:
            score=m+1.5*sd
            if method in ("BO-IV-all","RPD inverse"):
                extra=all_device_trend(wafers,bank) if method=="BO-IV-all" else hero_inverse(wafers,bank)[0]
                rank=lambda v:(rankdata(v)-1)/max(1,len(v)-1)
                if np.ptp(extra)>1e-9: score=.65*rank(score)+.35*rank(extra)
    score[~unused]=-np.inf
    return int(np.argmax(score))

def campaign(seed,sites=12,missing=.2,noise=.32,hero_mode="mixed",budget=6,methods=METHODS):
    anchor,bank=design(seed)
    kw=dict(sites=sites,missing=missing,noise=noise,hero_mode=hero_mode)
    initial=[observe(r,seed*10000+j*10+k,**kw)[0] for j,r in enumerate(anchor) for k in range(2)]
    threshold=np.quantile(np.concatenate([w["y"] for w in initial]),.95)
    rows=[]
    for method in methods:
        wafers=initial.copy()
        for step in range(budget):
            i=choose(wafers,bank,method,seed+step)
            for k in range(2): wafers.append(observe(bank[i],seed*10000+2000+step*10+k,**kw)[0])
        r,y,n,var=groups(wafers); best=r[np.argmax(y)]
        confirm=np.array([make_wafer(best,seed*10000+5000+k,**kw)[1]["iqe"] for k in range(12)])
        rows.append(dict(seed=seed,method=method,sites=sites,mode=hero_mode,noise=noise,
                         wafers=len(wafers),iqe=confirm.mean(),yield_hero=(confirm>threshold).mean(),
                         repeat_sd=np.sqrt(var),recipe=best.tolist()))
    return rows
