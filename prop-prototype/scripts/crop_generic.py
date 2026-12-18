import numpy as np, time, os, json, sys
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
NAME=sys.argv[1]; UMIN,UMAX,VMIN,VMAX,HMIN,HMAX=[float(x) for x in sys.argv[2:8]]
U=np.array([0.0163,-0.5559,-0.8311]); U/=np.linalg.norm(U)
E1=np.array([1.,0,0]); E1-=U*(E1@U); E1/=np.linalg.norm(E1); E2=np.cross(U,E1)
OFF=2.6369
MESH="/home/data/nvme1/splat2world-run/output-smoke/geometry/high_quality_mesh.ply"
NV,NF=19301077,38982897
with open(MESH,'rb') as f:
    hh=b""
    while b"end_header" not in hh: hh+=f.read(1)
    f.read(1); hoff=f.tell()
verts=np.memmap(MESH,dtype='<f4',mode='r',offset=hoff,shape=(NV,3))
inside=np.zeros(NV,dtype=bool)
CH=2_000_000
for i in range(0,NV,CH):
    c=np.asarray(verts[i:i+CH],dtype=np.float64)
    u=c@E1; v=c@E2; h=c@U+OFF
    inside[i:i+CH]=(u>=UMIN)&(u<=UMAX)&(v>=VMIN)&(v<=VMAX)&(h>=HMIN)&(h<=HMAX)
remap=np.full(NV,-1,dtype=np.int64); remap[inside]=np.arange(inside.sum())
foff=hoff+NV*12
faces=np.memmap(MESH,dtype=np.uint8,mode='r',offset=foff,shape=(NF,13))
keep=[]
for i in range(0,NF,CH):
    blk=np.asarray(faces[i:i+CH])
    idx=blk[:,1:].copy().view('<i4').reshape(-1,3)
    fm=inside[idx[:,0]]&inside[idx[:,1]]&inside[idx[:,2]]
    keep.append(remap[idx[fm]])
F=np.vstack(keep).astype('<i4'); V=np.asarray(verts[inside],dtype='<f4')
log(f"{NAME} crop verts", len(V), "faces", len(F))
Vl=V.astype(np.float64); u=Vl@E1; v=Vl@E2; h=Vl@U+OFF
UC,VC=(UMIN+UMAX)/2,(VMIN+VMAX)/2
ground=float(np.percentile(h,10))
L=np.stack([u-UC, v-VC, h-ground],axis=1)
log("local frame: x=u-%.2f y=v-%.2f z=h-(%.3f)"%(UC,VC,ground))
# ground mask in local frame
CELL=0.05; X0,Y0=L[:,0].min(),L[:,1].min()
NX=int((L[:,0].max()-X0)/CELL)+1; NY=int((L[:,1].max()-Y0)/CELL)+1
ix=np.clip(((L[:,0]-X0)/CELL).astype(int),0,NX-1); iy=np.clip(((L[:,1]-Y0)/CELL).astype(int),0,NY-1)
idx=iy*NX+ix
order=np.lexsort((L[:,2], idx)); zs=L[order,2]; idxs=idx[order]
starts=np.searchsorted(idxs, np.arange(NX*NY+1))
g=np.full(NX*NY, np.nan)
for c in range(NX*NY):
    a,b=starts[c],starts[c+1]
    if b>a: g[c]=zs[a+int(0.10*(b-a))]
g=g.reshape(NY,NX)
gm=np.nanmedian(g)
g=np.where(np.isnan(g), gm, g)
gs=ndimage.uniform_filter(g, size=5, mode='nearest')
gv=gs[iy,ix]
vmask=(L[:,2]-gv)>0.08
fmask=vmask[F[:,0]]&vmask[F[:,1]]&vmask[F[:,2]]
Fk=F[fmask]
log("above-ground faces:", len(Fk))
rows=np.concatenate([Fk[:,0],Fk[:,1],Fk[:,1],Fk[:,2],Fk[:,2],Fk[:,0]])
cols=np.concatenate([Fk[:,1],Fk[:,0],Fk[:,2],Fk[:,1],Fk[:,0],Fk[:,2]])
G=sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(V),len(V)))
ncomp,labels=connected_components(G,directed=False)
sizes=np.bincount(labels[Fk[:,0]]) if len(Fk) else np.array([0])
top=np.argsort(sizes)[::-1][:6]
log("components:", [(int(c),int(sizes[c])) for c in top])
best=top[0]; Fk2=Fk[labels[Fk[:,0]]==best]
used=np.unique(Fk2); remap2=np.full(len(V),-1,dtype=np.int64); remap2[used]=np.arange(len(used))
F2=remap2[Fk2]; V2=L[used].astype('<f4')
log(f"{NAME} target verts", len(V2), "faces", len(F2), "bbox min", V2.min(axis=0).round(3), "max", V2.max(axis=0).round(3))
def write_ply(path,Vv,Ff,comment):
    hdr=(f"ply\nformat binary_little_endian 1.0\ncomment {comment}\nelement vertex {len(Vv)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(Ff)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
    with open(path,'wb') as f:
        f.write(hdr); Vv.astype('<f4').tofile(f)
        rec=np.empty((len(Ff),13),dtype=np.uint8); rec[:,0]=3; rec[:,1:]=Ff.astype('<i4').view(np.uint8).reshape(len(Ff),12); rec.tofile(f)
    log("wrote", path, os.path.getsize(path))
outdir="/home/data/nvme1/splat2world-run/prop-prototype"
write_ply(f"{outdir}/{NAME}_target.ply", V2, F2, f"{NAME} target local frame")
write_ply(f"{outdir}/{NAME}_crop_local.ply", L.astype('<f4'), F, f"{NAME} crop local frame")
json.dump({"name":NAME,"centre_uv":[UC,VC],"ground_h":ground,"target_verts":int(len(V2)),"target_faces":int(len(F2)),"bbox_min":V2.min(axis=0).tolist(),"bbox_max":V2.max(axis=0).tolist(),"components_top":[(int(c),int(sizes[c])) for c in top]}, open(f"/tmp/{NAME}_target_info.json","w"), indent=2)
print("DONE",flush=True)
