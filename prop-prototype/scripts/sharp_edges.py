import numpy as np, time
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
U=np.array([0.0163,-0.5559,-0.8311]); U/=np.linalg.norm(U)
E1=np.array([1.,0,0]); E1-=U*(E1@U); E1/=np.linalg.norm(E1); E2=np.cross(U,E1)
OFF=2.6369; CU,CV=0.04,1.32
PATH="/home/data/nvme1/splat2world-run/prop-prototype/tower_crop.ply"
with open(PATH,'rb') as f:
    hh=b""
    nv=nf=None
    while b"end_header" not in hh:
        hh+=f.read(1)
        if b"element vertex" in hh and nv is None:
            pass
    f.read(1); hoff=f.tell()
# parse counts from header text
txt=hh.decode('ascii',errors='ignore')
for line in txt.splitlines():
    if line.startswith("element vertex"): nv=int(line.split()[-1])
    if line.startswith("element face"): nf=int(line.split()[-1])
log("crop nv,nf", nv, nf)
V=np.memmap(PATH,dtype='<f4',mode='r',offset=hoff,shape=(nv,3))
Fraw=np.memmap(PATH,dtype=np.uint8,mode='r',offset=hoff+nv*12,shape=(nf,13))
CH=2_000_000
# face normals in chunks
norm=np.empty((nf,3),dtype=np.float32)
for i in range(0,nf,CH):
    blk=np.asarray(Fraw[i:i+CH]); idx=blk[:,1:].view('<i4').reshape(-1,3)
    a=np.asarray(V[idx[:,0]],dtype=np.float64); b=np.asarray(V[idx[:,1]],dtype=np.float64); c=np.asarray(V[idx[:,2]],dtype=np.float64)
    nrm=np.cross(b-a,c-a); L=np.linalg.norm(nrm,axis=1,keepdims=True); L[L==0]=1
    norm[i:i+CH]=(nrm/L).astype(np.float32)
    log("normals chunk",i)
# edges: build all face edges, sort, find pairs
edges=[]; faceid=[]
for i in range(0,nf,CH):
    blk=np.asarray(Fraw[i:i+CH]); idx=blk[:,1:].view('<i4').reshape(-1,3)
    e=np.stack([idx[:,[0,1]],idx[:,[1,2]],idx[:,[2,0]]],axis=1).reshape(-1,2)
    e=np.sort(e,axis=1)
    edges.append(e); faceid.append(np.repeat(np.arange(i,i+len(idx)),3))
    log("edges chunk",i)
E=np.vstack(edges); FID=np.concatenate(faceid)
key=E[:,0].astype(np.int64)*nv+E[:,1]
order=np.argsort(key,kind='stable'); key=key[order]; E=E[order]; FID=FID[order]
# adjacent pairs with same key
same=key[1:]==key[:-1]
i0=np.where(same)[0]
log("interior edges (paired):", len(i0))
f1=FID[i0]; f2=FID[i0+1]
cos=np.einsum('ij,ij->i', norm[f1].astype(np.float64), norm[f2].astype(np.float64))
ang=np.degrees(np.arccos(np.clip(cos,-1,1)))
for thr in (25,35,50):
    log(f"edges with face angle >= {thr} deg:", int((ang>=thr).sum()))
thr=35.0
sel=i0[ang>=thr]
SE=E[sel]
log("sharp edges @35deg:", len(SE))
Va=np.asarray(V,dtype=np.float64)
pts=np.concatenate([Va[SE[:,0]], Va[SE[:,1]], (Va[SE[:,0]]+Va[SE[:,1]])/2],axis=0)
log("sharp sample points (endpoints+midpoints):", pts.shape)
# to local frame (u,v,h)
loc=np.column_stack([pts@E1-CU, pts@E2-CV, pts@U+OFF]).astype(np.float32)
rng=np.random.default_rng(3)
if len(loc)>600000: loc=loc[rng.choice(len(loc),600000,replace=False)]
np.save("/home/data/nvme1/splat2world-run/prop-prototype/sharp_points_local.npy", loc)
log("saved sharp_points_local.npy", loc.shape)
# also save sharp edge endpoints in local frame for reference (subsample)
se_loc=np.column_stack([Va[SE]@E1-CU, Va[SE]@E2-CV, Va[SE]@U+OFF]) if False else None
print("DONE",flush=True)
