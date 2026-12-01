import numpy as np, json, os, time
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
BASE="/home/data/nvme1/splat2world-run/prop-prototype"; OUT=os.path.join(BASE,"iter2")
Vl=np.load(os.path.join(OUT,"iter2_verts_local.npy")).astype(np.float64)
r=np.hypot(Vl[:,0],Vl[:,1]); z=Vl[:,2]
obj = ((r<=2.80)&(z>=-0.55)) | ((r>=1.90)&(r<=2.90)&(z>=-0.95)&(z<-0.55)) | ((r>2.80)&(z>=0.12))
ground_vert=~obj
log("object verts", int(obj.sum()), "non-object", int(ground_vert.sum()))
PATH=os.path.join(BASE,"tower_crop.ply")
with open(PATH,"rb") as f:
    hh=b""
    while b"end_header" not in hh: hh+=f.read(1)
    f.read(1); hoff=f.tell()
nv=nf=None
for line in hh.decode("ascii",errors="ignore").splitlines():
    if line.startswith("element vertex"): nv=int(line.split()[-1])
    if line.startswith("element face"): nf=int(line.split()[-1])
Vw=np.asarray(np.memmap(PATH,dtype="<f4",mode="r",offset=hoff,shape=(nv,3)))
Fraw=np.memmap(PATH,dtype=np.uint8,mode="r",offset=hoff+nv*12,shape=(nf,13))
CH=2_000_000; F=np.empty((nf,3),dtype=np.int32)
for i in range(0,nf,CH):
    blk=np.asarray(Fraw[i:i+CH]); F[i:i+CH]=blk[:,1:].view("<i4").reshape(-1,3)
face_ground = ground_vert[F[:,0]] & ground_vert[F[:,1]] & ground_vert[F[:,2]]
keep=~face_ground; Fk=F[keep]
used=np.zeros(nv,dtype=bool); used[Fk.ravel()]=True
remap=np.full(nv,-1,dtype=np.int64); remap[used]=np.arange(int(used.sum()))
Vk=Vw[used].astype("<f4"); Fk2=remap[Fk].astype("<i4")
outp=os.path.join(OUT,"tower_only.ply")
hdr=(f"ply\nformat binary_little_endian 1.0\ncomment iter2 tower-only v2 mask from tower_crop.ply\n"
     f"element vertex {len(Vk)}\nproperty float x\nproperty float y\nproperty float z\n"
     f"element face {len(Fk2)}\nproperty list uchar int vertex_indices\nend_header\n").encode()
with open(outp,"wb") as f:
    f.write(hdr); Vk.tofile(f)
    rec=np.empty((len(Fk2),13),dtype=np.uint8); rec[:,0]=3; rec[:,1:]=Fk2.view(np.uint8).reshape(len(Fk2),12); rec.tofile(f)
np.save(os.path.join(OUT,"iter2_ground_vert_mask.npy"), ground_vert)
np.save(os.path.join(OUT,"iter2_object_vert_mask.npy"), obj)
st={"mask_rule":"non-object = NOT( (r<=2.80 and z>=-0.55) or (1.90<=r<=2.90 and -0.95<=z<-0.55) or (r>2.80 and z>=0.12) ); in practice 294,132 of 294,327 non-object verts are the ground annulus r>2.80, z<0.12",
    "object_vertices":int(obj.sum()),"nonobject_vertices":int(ground_vert.sum()),
    "faces_removed":int(face_ground.sum()),"faces_kept":int(keep.sum()),
    "tower_only_verts":int(len(Vk)),"tower_only_faces":int(len(Fk2)),"tower_only_bytes":int(os.path.getsize(outp))}
json.dump(st, open(os.path.join(OUT,"iter2_mask_stats.json"),"w"), indent=2)
log(json.dumps(st,indent=1)); log("DONE")
