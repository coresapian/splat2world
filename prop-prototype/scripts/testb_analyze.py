import numpy as np, time, json, re
from scipy import sparse
from scipy.sparse.csgraph import connected_components
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
SEG="/home/data/nvme1/splat2world-run/instance-recon/output-smoke/segmentation"
p=f"{SEG}/object_000.ply"
with open(p,'rb') as f:
    raw=f.read(600)
    txt=raw.decode('ascii',errors='replace')
    nv=int(re.search(r"element vertex (\d+)", txt).group(1)); nf=int(re.search(r"element face (\d+)", txt).group(1))
with open(p,'rb') as f:
    hh=b""
    while b"end_header" not in hh: hh+=f.read(1)
    f.read(1); off=f.tell()
V=np.memmap(p,dtype='<f8',mode='r',offset=off,shape=(nv,3)).astype(np.float64)
foff=off+nv*24
fb=np.memmap(p,dtype=np.uint8,mode='r',offset=foff,shape=(nf,13))
F=fb[:,1:].copy().view('<u4').reshape(-1,3).astype(np.int64)
log("object_000: verts", nv, "faces", nf)
log("world bbox min", V.min(axis=0).round(2), "max", V.max(axis=0).round(2))
U=np.array([0.0163,-0.5559,-0.8311]); U/=np.linalg.norm(U)
E1=np.array([1.,0,0]); E1-=U*(E1@U); E1/=np.linalg.norm(E1); E2=np.cross(U,E1)
u=V@E1; v=V@E2; h=V@U+2.6369
log("(u,v,h) bbox: u [%.2f, %.2f]  v [%.2f, %.2f]  h [%.2f, %.2f]"%(u.min(),u.max(),v.min(),v.max(),h.min(),h.max()))
# instance_recon.json verdicts for instance 0 / this file
d=json.load(open(f"{SEG}/instance_recon.json"))
files=[o["file"] for o in d["objects"]]
log("objects list entries:", len(files), "object_000.ply in list:", "object_000.ply" in files)
inst0=[i for i in d["instances"] if i["instance"]==0][0]
log("instance 0: is_background", inst0["is_background"], "lifted_points", inst0["lifted_points"], "views_seen", inst0["views_seen"])
# edges: boundary / non-manifold
edges=np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); edges.sort(axis=1)
ek=edges[:,0]*nv+edges[:,1]
uk,cnt=np.unique(ek,return_counts=True)
log("unique edges", len(uk), "boundary (1 face)", int((cnt==1).sum()), "interior (2)", int((cnt==2).sum()), "non-manifold (>2)", int((cnt>2).sum()))
log("boundary edge share: %.1f%%"%(100*(cnt==1).mean()))
# components
rows=np.concatenate([F[:,0],F[:,1],F[:,1],F[:,2],F[:,2],F[:,0]]); cols=np.concatenate([F[:,1],F[:,0],F[:,2],F[:,1],F[:,0],F[:,2]])
G=sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(nv,nv))
nc,lab=connected_components(G,directed=False)
sizes=np.bincount(lab[F[:,0]])
log("face-connected components:", nc, "top sizes:", sorted(sizes,reverse=True)[:6])
# normals, raw + smoothed sharp fractions
e1=V[F[:,1]]-V[F[:,0]]; e2=V[F[:,2]]-V[F[:,0]]
fn=np.cross(e1,e2); ln=np.linalg.norm(fn,axis=1,keepdims=True); fn=fn/np.maximum(ln,1e-30)
log("degenerate faces (zero area):", int((ln.ravel()<=1e-30).sum()))
log("up-facing fraction (normal . U > 0.5):", float((fn@U>0.5).mean()).__round__(3), " down-facing (n.U < -0.5):", float((fn@U<-0.5).mean()).__round__(3))
fe=np.repeat(np.arange(nf),3)
Einc=sparse.csr_matrix((np.ones(len(ek)),(np.repeat(np.arange(len(uk)),1)[np.argsort(ek,kind='stable')] if False else np.searchsorted(uk,ek), fe)),shape=(len(uk),nf))
rowcnt=np.diff(Einc.indptr); interior=rowcnt==2
Esub=Einc[interior]; f0=Esub.indices[0::2]; f1=Esub.indices[1::2]
cosr=np.einsum('ij,ij->i', fn[f0], fn[f1]); angr=np.degrees(np.arccos(np.clip(cosr,-1,1)))
for th in (15,25,35): log(f"RAW interior edges >= {th} deg: {(angr>=th).mean()*100:.2f}%")
A=sparse.csr_matrix((np.ones(len(f0)*2),(np.r_[f0,f1],np.r_[f1,f0])),shape=(nf,nf))+sparse.identity(nf)
deg=np.asarray(A.sum(axis=1)).ravel(); sm=fn.copy()
for it in range(25):
    sm=A@sm; sm=sm/np.maximum(deg,1)[:,None]; sm=sm/np.maximum(np.linalg.norm(sm,axis=1,keepdims=True),1e-30)
coss=np.einsum('ij,ij->i', sm[f0], sm[f1]); angs=np.degrees(np.arccos(np.clip(coss,-1,1)))
for th in (15,25): log(f"SMOOTHED interior edges >= {th} deg: {(angs>=th).mean()*100:.3f}%  count {(angs>=th).sum()}")
# profile along u (long axis): h_p99 per 0.5 bin
bins=np.arange(u.min(), u.max(), 0.5)
prof=[]
for i in range(len(bins)-1):
    m=(u>=bins[i])&(u<bins[i+1])
    prof.append(float(np.percentile(h[m],99)) if m.sum()>=5 else None)
log("h_p99 profile along u (0.5 bins): "+" ".join(f"{bins[i]:+.1f}:{('%.2f'%x) if x is not None else '--'}" for i,x in enumerate(prof)))
# local frame export: x=u-cu, y=v-cv, z=h-hmin
cu,cv=(u.min()+u.max())/2,(v.min()+v.max())/2
L=np.stack([u-cu, v-cv, h-h.min()],axis=1).astype('<f4')
def write_ply(path,Vv,Ff,comment):
    hdr=(f"ply\nformat binary_little_endian 1.0\ncomment {comment}\nelement vertex {len(Vv)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(Ff)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
    with open(path,'wb') as f:
        f.write(hdr); Vv.astype('<f4').tofile(f)
        rec=np.empty((len(Ff),13),dtype=np.uint8); rec[:,0]=3; rec[:,1:]=Ff.astype('<i4').view(np.uint8).reshape(len(Ff),12); rec.tofile(f)
    log("wrote", path)
write_ply("/home/data/nvme1/splat2world-run/prop-prototype/seg_target.ply", L, F, "object_000.ply (InstanceRecon background instance) in prop-local frame x=u-cu y=v-cv z=h-hmin, NO masking or cleanup")
print("DONE",flush=True)
