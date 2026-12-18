import numpy as np, time, json
from scipy import sparse
from scipy.sparse.csgraph import connected_components
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
p="/home/data/nvme1/splat2world-run/prop-prototype/truck_target.ply"
with open(p,'rb') as f:
    hh=b""
    while b"end_header" not in hh: hh+=f.read(1)
    f.read(1); off=f.tell()
NV,NF=23876,47296
V=np.memmap(p,dtype='<f4',mode='r',offset=off,shape=(NV,3)).astype(np.float64)
foff=off+NV*12
fb=np.memmap(p,dtype=np.uint8,mode='r',offset=foff,shape=(NF,13))
F=fb[:,1:].copy().view('<i4').reshape(-1,3).astype(np.int64)
log("loaded", NV, NF)
# face normals
e1=V[F[:,1]]-V[F[:,0]]; e2=V[F[:,2]]-V[F[:,0]]
fn=np.cross(e1,e2); ln=np.linalg.norm(fn,axis=1,keepdims=True); fn=fn/np.maximum(ln,1e-30)
# edge -> faces
edges=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]])
edges.sort(axis=1)
ek=edges[:,0]*NV+edges[:,1]
uk,inv=np.unique(ek,return_inverse=True)
fe=np.repeat(np.arange(NF),3)
Einc=sparse.csr_matrix((np.ones(len(ek)),(inv,fe)),shape=(len(uk),NF))
rowcnt=np.diff(Einc.indptr)
interior=rowcnt==2
Esub=Einc[interior]
face_of_edge=np.stack([Esub.indices[0::2],Esub.indices[1::2]],axis=1).astype(np.int64)
log("edges", len(uk), "interior", int(interior.sum()))
f0=face_of_edge[:,0]; f1=face_of_edge[:,1]
# RAW dihedral stats
cosr=np.einsum('ij,ij->i', fn[f0], fn[f1]); angr=np.degrees(np.arccos(np.clip(cosr,-1,1)))
for th in (15,25,35):
    log(f"RAW edges >= {th} deg: {(angr>=th).mean()*100:.2f}%")
# adjacency smoothing of face normals, 25 iterations (spec iter2 protocol)
A=sparse.csr_matrix((np.ones(len(f0)*2), (np.r_[f0,f1], np.r_[f1,f0])), shape=(NF,NF))
A=A+sparse.identity(NF)
deg=np.asarray(A.sum(axis=1)).ravel()
sm=fn.copy()
for it in range(25):
    sm=A@sm; sm=sm/np.maximum(deg,1)[:,None]
    sm=sm/np.maximum(np.linalg.norm(sm,axis=1,keepdims=True),1e-30)
coss=np.einsum('ij,ij->i', sm[f0], sm[f1]); angs=np.degrees(np.arccos(np.clip(coss,-1,1)))
for th in (15,20,25):
    log(f"SMOOTHED edges >= {th} deg: {(angs>=th).mean()*100:.3f}%  count {(angs>=th).sum()}")
# sharp points = midpoints of smoothed-sharp edges at 15 deg
ue=np.stack([uk//NV, uk%NV],axis=1)
mid=(V[ue[:,0]]+V[ue[:,1]])/2
sharp_mask=np.zeros(len(uk),dtype=bool); sharp_mask[np.where(interior)[0]]=(angs>=15)[:interior.sum()] if False else angs>=15
pts=mid[sharp_mask]
log("sharp points (15 deg, smoothed):", len(pts))
np.save("/tmp/truck_sharp_pts.npy", pts)
# cluster sharp points: grid 0.06 + connected components on occupied cells (26-conn via dilation)
if len(pts):
    cell=0.06
    gi=np.floor(pts/cell).astype(np.int64)
    key={}
    cells={}
    for i,g in enumerate(map(tuple,gi)): cells.setdefault(g,[]).append(i)
    cellist=list(cells.keys()); cidx={c:i for i,c in enumerate(cellist)}
    rows=[];cols=[]
    for c,i in cidx.items():
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                for dz in (-1,0,1):
                    j=cidx.get((c[0]+dx,c[1]+dy,c[2]+dz))
                    if j is not None: rows.append(i); cols.append(j)
    G=sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(cellist),len(cellist)))
    nc,lab=connected_components(G,directed=False)
    log("clusters:", nc)
    out=[]
    for c in range(nc):
        members=[cc for cc in range(len(cellist)) if lab[cc]==c]
        sel=np.concatenate([cells[cellist[m]] for m in members])
        P=pts[sel]
        if len(P)<25: continue
        cen=P.mean(axis=0); Q=P-cen
        cov=Q.T@Q/len(P); evals,evecs=np.linalg.eigh(cov)
        d=evecs[:,-1]; ext=Q@d
        resid=np.sqrt(np.maximum(evals[0]+evals[1],0))
        out.append({"n_points":int(len(P)),"centre":cen.round(3).tolist(),"direction":d.round(3).tolist(),
                    "extent_min":float(ext.min()),"extent_max":float(ext.max()),"length":float(ext.max()-ext.min()),
                    "line_residual_rms":float(resid), "evals":evals.round(4).tolist()})
    out.sort(key=lambda o:-o["n_points"])
    for o in out: log("cluster:", o)
    json.dump(out, open("/tmp/truck_line_clusters.json","w"), indent=2)
# profile detector along s: z_p99 in 0.025 bins, full width and centre strip
for wmax,name in [(0.35,"full width |w|<=0.35"), (0.12,"centre strip |w|<=0.12")]:
    m=np.abs(V[:,1])<=wmax
    s=V[m,0]; z=V[m,2]
    bins=np.arange(-1.9,0.45,0.025)
    prof=[]
    for i in range(len(bins)-1):
        mm=(s>=bins[i])&(s<bins[i+1])
        prof.append(float(np.percentile(z[mm],99)) if mm.sum()>=5 else None)
    log(f"profile {name}: "+" ".join(f"{bins[i]:+.2f}:{('%.2f'%p_) if p_ is not None else '--'}" for i,p_ in enumerate(prof)))
print("DONE",flush=True)
