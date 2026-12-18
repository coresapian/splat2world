import numpy as np, time, os, json
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
p="/home/data/nvme1/splat2world-run/prop-prototype/truck_crop.ply"
with open(p,'rb') as f:
    hh=b""
    while b"end_header" not in hh: hh+=f.read(1)
    f.read(1); off=f.tell()
NV,NF=140678,281546
V=np.memmap(p,dtype='<f4',mode='r',offset=off,shape=(NV,3)).astype(np.float64)
foff=off+NV*12
fb=np.memmap(p,dtype=np.uint8,mode='r',offset=foff,shape=(NF,13))
F=fb[:,1:].copy().view('<i4').reshape(-1,3).astype(np.int64)
U=np.array([0.0163,-0.5559,-0.8311]); U/=np.linalg.norm(U)
E1=np.array([1.,0,0]); E1-=U*(E1@U); E1/=np.linalg.norm(E1); E2=np.cross(U,E1)
C0=np.array([3.35,-5.65]); A=np.array([0.46,-0.89]); A/=np.linalg.norm(A); W=np.array([-A[1],A[0]])
u=V@E1; v=V@E2; h=V@U+2.6369
du=u-C0[0]; dv=v-C0[1]; s=du*A[0]+dv*A[1]; w=du*W[0]+dv*W[1]
z=h+0.90  # road near truck ~ -0.90 -> z~0
L=np.stack([s,w,z],axis=1)
log("local frame built; z range", z.min().round(3), z.max().round(3))
# ground estimate: per-cell (0.1) 10th-percentile height, smoothed
CELL=0.1; S0,W0=-2.0,-1.2; NS,NW=40,24
isx=np.clip(((s-S0)/CELL).astype(int),0,NS-1); iw=np.clip(((w-W0)/CELL).astype(int),0,NW-1)
idx=iw*NS+isx
order=np.lexsort((z, idx))
zs=z[order]; idxs=idx[order]
# per-cell p10 via segment percentile approx: take value at 10% position in each segment
starts=np.searchsorted(idxs, np.arange(NS*NW+1))
g=np.zeros(NS*NW)
for c in range(NS*NW):
    a,b=starts[c],starts[c+1]
    g[c]=zs[a+int(0.10*(b-a))] if b>a else np.nan
g=g.reshape(NW,NS)
gfill=np.where(np.isnan(g), np.nanmedian(g), g)
gs=ndimage.uniform_filter(gfill, size=5, mode='nearest')
ground=gs[iw,isx]
above=z-ground
vmask=above>0.10
log("verts above ground+0.10:", int(vmask.sum()), "of", NV)
fmask=vmask[F[:,0]]&vmask[F[:,1]]&vmask[F[:,2]]
Fk=F[fmask]
log("faces kept:", len(Fk))
# largest connected component over kept faces (vertex adjacency)
rows=np.concatenate([Fk[:,0],Fk[:,1],Fk[:,1],Fk[:,2],Fk[:,2],Fk[:,0]])
cols=np.concatenate([Fk[:,1],Fk[:,0],Fk[:,2],Fk[:,1],Fk[:,0],Fk[:,2]])
G=sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(NV,NV))
ncomp,labels=connected_components(G, directed=False)
sizes=np.bincount(labels[Fk[:,0]])
top=np.argsort(sizes)[::-1][:6]
log("components (by face count):", [(int(c), int(sizes[c])) for c in top])
best=top[0]
keepf=labels[Fk[:,0]]==best
Fk2=Fk[keepf]
used=np.unique(Fk2)
remap=np.full(NV,-1,dtype=np.int64); remap[used]=np.arange(len(used))
F2=remap[Fk2]; V2=L[used].astype('<f4')
log("truck-only target: verts", len(V2), "faces", len(F2), "bbox min", V2.min(axis=0).round(3), "max", V2.max(axis=0).round(3))
def write_ply(path, Vv, Ff, comment):
    hdr=(f"ply\nformat binary_little_endian 1.0\ncomment {comment}\nelement vertex {len(Vv)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(Ff)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
    with open(path,'wb') as f:
        f.write(hdr); Vv.astype('<f4').tofile(f)
        rec=np.empty((len(Ff),13),dtype=np.uint8); rec[:,0]=3; rec[:,1:]=Ff.astype('<i4').view(np.uint8).reshape(len(Ff),12); rec.tofile(f)
    log("wrote", path, os.path.getsize(path))
outdir="/home/data/nvme1/splat2world-run/prop-prototype"
write_ply(f"{outdir}/truck_target.ply", V2, F2, "truck-only target, prop-local frame x=s(along axis) y=w z=h+0.90; ground mask h>local ground+0.10, largest component")
write_ply(f"{outdir}/truck_crop_local.ply", L.astype('<f4'), F, "full truck crop in prop-local frame")
json.dump({"centre_uv":C0.tolist(),"axis_uv":A.tolist(),"z_offset":0.90,"ground_rule":"per-cell p10 height, 5-cell uniform smooth, keep > ground+0.10","target_verts":int(len(V2)),"target_faces":int(len(F2)),"target_bbox_min":V2.min(axis=0).tolist(),"target_bbox_max":V2.max(axis=0).tolist(),"components_top":[(int(c),int(sizes[c])) for c in top]}, open("/tmp/truck_target_info.json","w"), indent=2)
print("DONE",flush=True)
