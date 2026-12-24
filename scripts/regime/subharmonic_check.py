import h5py,numpy as np,sys
FIT=55; dt=0.1
def design(t,fr,k):
    w=2*np.pi*fr*np.outer(t,np.arange(1,k+1)); return np.hstack([np.ones((len(t),1)),np.cos(w),np.sin(w)])
def check(y,fr,k,M):
    t=np.arange(70)*dt; a=design(t[:FIT],fr,k); c=np.linalg.lstsq(a,y[:FIT],rcond=1e-6)[0]
    e=design(t[FIT:],fr,k)@c-y[FIT:]; return float((e**2).sum()/((y[FIT:]-M)**2).sum())
def best(y,fp,n,M):
    # harmonics of fp/n up to the same top frequency as KMAX=8 harmonics of fp
    fr=fp/n; K=8*n
    out=[]
    for k in range(1,K+1):
        if fr*k>0.5/dt: break
        if 2*k+1>=FIT: break
        out.append((check(y,fr,k,M),k))
    return min(out)
tr=h5py.File(sys.argv[1],'r'); te=h5py.File(sys.argv[2],'r')
keys=[(a,k) for a in tr for k in tr[a]]
mu=sum(tr[a][k]['ux'][:].astype(np.float64).sum(0) for a,k in keys)/(800*len(keys)); mv=sum(tr[a][k]['uy'][:].astype(np.float64).sum(0) for a,k in keys)/(800*len(keys))
M=np.concatenate([mu.ravel(),mv.ravel()])
src=sys.argv[3] if len(sys.argv)>3 else None
for a in te:
  for k in te[a]:
    g=te[a][k]; fp=float(k[1:].replace('p','.'))
    y=np.hstack([g['ux'][:70].reshape(70,-1),g['uy'][:70].reshape(70,-1)]).astype(np.float64)
    r={n:best(y,fp,n,M) for n in (1,2,3,4)}
    print(f"{a}_{k:6s} cycles in hindcast {fp*7:.2f} | " + "  ".join(f"T={n}/f: {r[n][0]:.5f} (k={r[n][1]})" for n in r))
