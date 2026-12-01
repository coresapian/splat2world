import numpy as np, time, struct
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
U=np.array([0.0163,-0.5559,-0.8311]); U/=np.linalg.norm(U)
E1=np.array([1.,0,0]); E1-=U*(E1@U); E1/=np.linalg.norm(E1); E2=np.cross(U,E1)
OFF=2.6369; CU,CV=0.04,1.32
R_CROP=3.1; H_MIN,H_MAX=-1.7,1.35
log(f"CROP cylinder: centre uv=({CU},{CV}) radius={R_CROP} H in [{H_MIN},{H_MAX}]  (H = U.p + {OFF})")
log("E1",E1.round(4),"E2",E2.round(4),"U",U.round(4))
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
    u=c@E1-CU; v=c@E2-CV; h=c@U+OFF
    inside[i:i+CH]=(np.hypot(u,v)<=R_CROP)&(h>=H_MIN)&(h<=H_MAX)
    log("vertex pass chunk",i,"inside so far",int(inside.sum()))
remap=np.full(NV,-1,dtype=np.int64); remap[inside]=np.arange(inside.sum())
log("crop vertices:", int(inside.sum()))
# faces: offset after verts
foff=hoff+NV*12
faces=np.memmap(MESH,dtype=np.uint8,mode='r',offset=foff,shape=(NF,13))
keep_faces=[]
for i in range(0,NF,CH):
    blk=np.asarray(faces[i:i+CH])
    idx=blk[:,1:].copy().view('<i4').reshape(-1,3)
    m=inside[i*0:0]  # placeholder
    gidx=np.arange(i,min(i+CH,NF))
    fm=inside[idx[:,0]]&inside[idx[:,1]]&inside[idx[:,2]]
    keep_faces.append(remap[idx[fm]])
    log("face pass chunk",i,"kept so far",sum(len(k) for k in keep_faces))
F=np.vstack(keep_faces).astype('<i4')
V=np.asarray(verts[inside],dtype='<f4')
log("crop faces:", len(F), "verts:", len(V))
log("crop world bounds min", V.min(axis=0).round(3), "max", V.max(axis=0).round(3))
out="/home/data/nvme1/splat2world-run/prop-prototype/tower_crop.ply"
import os; os.makedirs(os.path.dirname(out),exist_ok=True)
hdr=(f"ply\nformat binary_little_endian 1.0\ncomment splat2world prop prototype crop of output-smoke high_quality_mesh.ply\ncomment cylinder centre_uv=({CU},{CV}) radius={R_CROP} H=[{H_MIN},{H_MAX}] up=({U[0]:.4f},{U[1]:.4f},{U[2]:.4f}) H=U.p+{OFF}\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
with open(out,'wb') as f:
    f.write(hdr); V.tofile(f)
    rec=np.empty((len(F),13),dtype=np.uint8)
    rec[:,0]=3; rec[:,1:]=F.view(np.uint8).reshape(len(F),12)
    rec.tofile(f)
log("wrote", out, os.path.getsize(out), "bytes")
print("DONE",flush=True)
