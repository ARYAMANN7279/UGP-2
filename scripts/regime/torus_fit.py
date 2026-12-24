import h5py,numpy as np,itertools,sys
f=h5py.File('challenge_2_2/data/Challenge2_2_train.h5','r')
keys=[(a,k) for a in f for k in f[a]]
mu=sum(f[a][k]['ux'][:].astype(np.float64).sum(0) for a,k in keys)/(800*len(keys)); mv=sum(f[a][k]['uy'][:].astype(np.float64).sum(0) for a,k in keys)/(800*len(keys))
M=np.concatenate([mu.ravel(),mv.ravel()])
dt=0.1; R=12; FIT=55
def freqs(fp,fs,Kp,Ks):
    out=[m*fp for m in range(1,Kp+1)]
    if fs is not None:
        for n in range(1,Ks+1):
            out+=[n*fs+m*fp for m in range(-Kp,Kp+1)]
    return [x for x in out if x>1e-6]
def design(t,fr):
    w=2*np.pi*np.outer(t,fr); return np.hstack([np.ones((len(t),1)),np.cos(w),np.sin(w)])
def fit_pred(C,tf,tp,fr,lam):
    A=design(tf,fr); coef=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@C); return design(tp,fr)@coef
def forecast(H,fp,Kp,Ks,lam=1e-3):
    Hm=H.mean(0); U,S,Vt=np.linalg.svd(H-Hm,full_matrices=False); C=U[:,:R]*S[:R]; V=Vt[:R]
    t=np.arange(270)*dt
    best=None
    cands=[None] if Ks==0 else list(np.arange(0.14,0.34,0.002))
    for fs in cands:
        fr=freqs(fp,fs,Kp,Ks)
        p=fit_pred(C[:FIT],t[:FIT],t[FIT:70],fr,lam)
        e=((p-C[FIT:70])**2).sum()
        if best is None or e<best[0]: best=(e,fs)
    fr=freqs(fp,best[1],Kp,Ks)
    p=fit_pred(C,t[:70],t[70:200],fr,lam)
    return Hm+p@V, best[1], best[0]/((C[FIT:70])**2).sum()
def nmse(P,T):
    return np.mean(((P-T)**2).sum(1)/((T-M)**2).sum(1))
cases=sys.argv[1].split(',')
for c in cases:
    a,k=c.split('_'); g=f[a][k]; fp=float(k[1:].replace('p','.'))
    X=np.hstack([g['ux'][:].reshape(800,-1),g['uy'][:].reshape(800,-1)]).astype(np.float64)
    res={}
    for s in range(100,601,50):
        H=X[s:s+70]; T=X[s+70:s+200]
        for name,(Kp,Ks) in {'periodic':(4,0),'torus':(2,1),'torus22':(2,2)}.items():
            P,fs,chk=forecast(H,fp,Kp,Ks)
            res.setdefault(name,[]).append((nmse(P,T),fs))
    print(c, ' | '.join(f"{n}: {np.mean([r[0] for r in v]):.3f} (med {np.median([r[0] for r in v]):.3f}, fs~{np.median([r[1] for r in v if r[1]]) if v[0][1] else 0:.3f})" for n,v in res.items()))
