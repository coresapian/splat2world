import numpy as np, time
t0=time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
U=np.array([0.0163,-0.5559,-0.8311]); U/=np.linalg.norm(U)
E1=np.array([1.,0,0]); E1-=U*(E1@U); E1/=np.linalg.norm(E1); E2=np.cross(U,E1)
OFF=2.6369
log("E1",E1.round(4),"E2",E2.round(4),"U(up)",U.round(4))
look=np.array([0.005,0.081,2.496])
CU, CV = float(look@E1), float(look@E2)
log("tower centre uv from look-at:", round(CU,3), round(CV,3), "look-at height:", round(float(look@U+OFF),3))
np.save("/tmp/frame.npy", np.vstack([E1,E2,U,[CU,CV,OFF]]))
MESH="/home/data/nvme1/splat2world-run/output-smoke/geometry/high_quality_mesh.ply"
with open(MESH,'rb') as f:
    hh=b""
    while b"end_header" not in hh: hh+=f.read(1)
    f.read(1); hoff=f.tell()
verts=np.memmap(MESH,dtype='<f4',mode='r',offset=hoff,shape=(19301077,3))
keep=[]; CH=2_000_000
for i in range(0,19301077,CH):
    c=np.asarray(verts[i:i+CH],dtype=np.float64)
    u=c@E1-CU; v=c@E2-CV; h=c@U+OFF
    r=np.hypot(u,v)
    m=(r<7)&(h>-4)&(h<3)
    keep.append(np.column_stack([u,v,h,r])[m].astype(np.float32))
    log("chunk",i,"kept",sum(len(k) for k in keep))
s=np.vstack(keep); np.save("/tmp/tower_local2.npy", s)
log("local points", s.shape)
for hlo,hhi in [(-3.0,-2.0),(-2.0,-1.2),(-1.2,-0.6),(-0.6,-0.25),(-0.25,0.05),(0.05,0.35),(0.35,0.6),(0.6,0.85),(0.85,1.1),(1.1,1.4),(1.4,1.8),(1.8,2.3)]:
    m=(s[:,2]>=hlo)&(s[:,2]<hhi)
    if m.sum()>100:
        log(f"H {hlo}..{hhi}: n={m.sum()} radial hist 0.5:", np.histogram(s[m,3],bins=np.arange(0,7.01,0.5))[0].tolist())
# angular check at column level: points H in (-1.2,-0.3), r in (1.8,3.2): histogram angle
m=(s[:,2]>-1.2)&(s[:,2]<-0.3)&(s[:,3]>1.6)&(s[:,3]<3.4)
ang=np.degrees(np.arctan2(s[m,1],s[m,0]))%360
log("column-band angle hist 15deg:", np.histogram(ang,bins=np.arange(0,361,15))[0].tolist(), "n=", m.sum())
print("DONE",flush=True)
