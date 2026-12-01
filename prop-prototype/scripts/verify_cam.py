import numpy as np
pts=np.load("/tmp/sparse.npy")
lines=[]
with open("/home/data/nvme1/splat2world-run/work-smoke/sparse-txt-undistorted/images.txt") as f:
    for l in f:
        if l.startswith('#') or not l.strip(): continue
        lines.append(l)
# image lines are those whose 10th token is a name ending .jpg/.png ; points2d lines have many tokens
img_lines=[]
for l in lines:
    p=l.split()
    if len(p)>=10 and ('.jpg' in p[9] or '.png' in p[9]):
        img_lines.append(p)
print("images found:", len(img_lines))
f_,cx,cy=2845.0671,1887.5,1061.5
for k in range(3):
    p=img_lines[k]
    qw,qx,qy,qz=[float(x) for x in p[1:5]]
    t=np.array([float(x) for x in p[5:8]])
    R=np.array([
      [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)],
      [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
      [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)]])
    Xc=(R@pts.T).T+t
    front=Xc[:,2]>0
    u=f_*Xc[:,0]/Xc[:,2]+cx; v=f_*Xc[:,1]/Xc[:,2]+cy
    inside=front&(u>=0)&(u<3775)&(v>=0)&(v<2123)
    print(p[9], "centre", (-R.T@t).round(2), "front frac", front.mean().round(3), "inside count", inside.sum())
print("DONE")
