import numpy as np, time, os
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
U=np.array([0.0163,-0.5559,-0.8311]); U/=np.linalg.norm(U)
E1=np.array([1.,0,0]); E1-=U*(E1@U); E1/=np.linalg.norm(E1); E2=np.cross(U,E1)
OFF=2.6369
# truck local frame: centre C0 in (u,v), long axis A in (u,v) plane
C0=np.array([3.35,-5.65]); A=np.array([0.46,-0.89]); A/=np.linalg.norm(A); W=np.array([-A[1],A[0]])
S_MIN,S_MAX,W_MIN,W_MAX,H_MIN,H_MAX=-2.0,2.0,-1.2,1.2,-2.7,0.15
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
    du=u-C0[0]; dv=v-C0[1]
    s=du*A[0]+dv*A[1]; w=du*W[0]+dv*W[1]
    inside[i:i+CH]=(s>=S_MIN)&(s<=S_MAX)&(w>=W_MIN)&(w<=W_MAX)&(h>=H_MIN)&(h<=H_MAX)
    log("vchunk",i,int(inside.sum()))
remap=np.full(NV,-1,dtype=np.int64); remap[inside]=np.arange(inside.sum())
foff=hoff+NV*12
faces=np.memmap(MESH,dtype=np.uint8,mode='r',offset=foff,shape=(NF,13))
keep=[]
for i in range(0,NF,CH):
    blk=np.asarray(faces[i:i+CH])
    idx=blk[:,1:].copy().view('<i4').reshape(-1,3)
    fm=inside[idx[:,0]]&inside[idx[:,1]]&inside[idx[:,2]]
    keep.append(remap[idx[fm]])
    log("fchunk",i)
F=np.vstack(keep).astype('<i4'); V=np.asarray(verts[inside],dtype='<f4')
log("truck crop verts",len(V),"faces",len(F))
out="/home/data/nvme1/splat2world-run/prop-prototype/truck_crop.ply"
hdr=(f"ply\nformat binary_little_endian 1.0\ncomment truck crop from output-smoke mesh, WORLD coords\ncomment local frame: s along ({A[0]:.3f},{A[1]:.3f}) in (E1,E2), centre uv=({C0[0]},{C0[1]}), h=U.p+{OFF}, box s[{S_MIN},{S_MAX}] w[{W_MIN},{W_MAX}] h[{H_MIN},{H_MAX}]\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
with open(out,'wb') as f:
    f.write(hdr); V.tofile(f)
    rec=np.empty((len(F),13),dtype=np.uint8); rec[:,0]=3; rec[:,1:]=F.view(np.uint8).reshape(len(F),12); rec.tofile(f)
log("wrote",out,os.path.getsize(out))
# quick stats in local frame
Vl=V.astype(np.float64); u=Vl@E1; v=Vl@E2; h=Vl@U+OFF
du=u-C0[0]; dv=v-C0[1]; s=du*A[0]+dv*A[1]; w=du*W[0]+dv*W[1]
hist,edges=np.histogram(h,bins=28,range=(-2.7,0.15))
for i,c in enumerate(hist): print(f"h {edges[i]:+.2f}..{edges[i+1]:+.2f}: {c}")
print("DONE",flush=True)
