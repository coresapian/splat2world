"""Test4: per-azimuth-sector slab profile. 24 sectors; per sector, slab-top
band (z 0.08-0.19) counts per 0.05 r bin; sector rim = outer edge of last bin
>= 50% of the sector's interior (r 2.40-2.60) median; also sector rim z from
z_p90 of band verts in the rim bin. Report the sector rim distribution."""
import numpy as np

BASE = "/home/data/nvme1/splat2world-run/prop-prototype"
Vk = np.load(f"{BASE}/full4_toweronly_local.npy")
x, y, z = Vk[:, 0], Vk[:, 1], Vk[:, 2]
r = np.hypot(x, y); th = np.arctan2(y, x)
NS = 24
rbins = np.arange(2.20, 3.30, 0.05)
rims = []
for s in range(NS):
    t0_, t1_ = -np.pi + s * 2 * np.pi / NS, -np.pi + (s + 1) * 2 * np.pi / NS
    ms = (th >= t0_) & (th < t1_)
    counts = []
    for a in rbins:
        m = ms & (r >= a) & (r < a + 0.05) & (z >= 0.08) & (z < 0.19)
        counts.append(int(m.sum()))
    interior = [c for c, a in zip(counts, rbins) if 2.40 <= a + 0.025 <= 2.60]
    med = float(np.median(interior)) if interior else 0
    full = [i for i, c in enumerate(counts) if c >= 0.5 * med]
    rim = float(rbins[full[-1]] + 0.05) if full else None
    # rim z: z_p90 of band verts in the last full bin
    rz = None
    if full:
        a = rbins[full[-1]]
        m = ms & (r >= a) & (r < a + 0.05) & (z >= 0.08) & (z < 0.19)
        if m.sum() > 10: rz = float(np.percentile(z[m], 90))
    rims.append(rim)
    print(f"sector {s:2d} th [{np.degrees(t0_):6.0f},{np.degrees(t1_):6.0f}): interior_med={med:6.0f} rim={rim} rim_z_p90={rz if rz is None else round(rz,3)} counts={[c for c in counts]}")
rims_a = np.array([v for v in rims if v is not None])
print(f"\nsector rims: n={len(rims_a)} median={np.median(rims_a):.3f} mean={rims_a.mean():.3f} std={rims_a.std():.3f} min={rims_a.min():.2f} max={rims_a.max():.2f}")
print("rim histogram:", np.histogram(rims_a, bins=np.arange(2.2, 3.31, 0.05))[0])
print("TEST4_DONE")
