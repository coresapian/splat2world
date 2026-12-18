import json, time, os, sys
import numpy as np, torch
from PIL import Image
from pathlib import Path
sys.path.insert(0, "/home/data/nvme1/mapsplat-test/repo")
from mapanything.models.mapsplat import load_mapsplat
from mapanything.utils.image import load_images
from mapanything.utils.gaussian_inference import save_gaussians_ply

BASE=Path("/home/data/nvme1/mapsplat-test")
def psnr_l1(render_rgb, orig_path):
    # render_rgb: (H,W,3) float 0-1 tensor/array
    im=Image.open(orig_path).convert("RGB")
    h,w = render_rgb.shape[:2]
    im=im.resize((w,h), Image.LANCZOS)
    a=np.asarray(im).astype(np.float64)/255.0
    r=np.clip(render_rgb.astype(np.float64),0,1)
    mse=np.mean((a-r)**2); l1=np.mean(np.abs(a-r))
    psnr=99.0 if mse==0 else 10*np.log10(1.0/mse)
    return float(psnr), float(l1)

def run(folder, names, tag, model):
    views=load_images([str(Path(folder)/n) for n in names])
    t0=time.time(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    g=model.infer_gaussians(views)
    torch.cuda.synchronize(); dt=time.time()-t0
    peak=torch.cuda.max_memory_allocated()/1024**2
    out=BASE/f"output_{tag}"; out.mkdir(parents=True, exist_ok=True)
    n=save_gaussians_ply(out/"gaussians.ply", g)
    # render at own poses
    rgb, depth, alpha = model.render(g, g["camera_poses"], g["intrinsics"])
    rgb_np=rgb.detach().cpu().numpy() if torch.is_tensor(rgb) else np.asarray(rgb)
    print(f"render shape {rgb_np.shape} dtype {rgb_np.dtype} min {rgb_np.min()} max {rgb_np.max()}")
    # rgb may be (N,H,W,3) or (N,3,H,W)
    if rgb_np.ndim==4 and rgb_np.shape[-1]!=3 and rgb_np.shape[1]==3:
        rgb_np=np.transpose(rgb_np,(0,2,3,1))
    metrics=[]
    for i,name in enumerate(names):
        p,l=psnr_l1(rgb_np[i], Path(folder)/name)
        metrics.append({"name":name,"psnr":p,"l1":l}); print(tag, name, "PSNR", p, "L1", l)
    res={"tag":tag,"names":names,"wall_s_infer":dt,"peak_mem_MiB_infer":peak,"gaussian_count":int(n),
         "ply_bytes":(out/"gaussians.ply").stat().st_size,
         "height":int(g["height"]),"width":int(g["width"]),
         "intrinsics":g["intrinsics"].detach().cpu().numpy().tolist(),
         "camera_poses_c2w":g["camera_poses"].detach().cpu().numpy().tolist(),
         "input_metrics":metrics,
         "mean_psnr":float(np.mean([m["psnr"] for m in metrics])),"mean_l1":float(np.mean([m["l1"] for m in metrics]))}
    with open(out/"metrics.json","w") as f: json.dump(res,f,indent=1)
    return g,res,rgb_np

def main():
    device=torch.device("cuda")
    print("loading model..."); t0=time.time()
    model=load_mapsplat("mehark/mapsplat", device=device)
    print("model loaded in", time.time()-t0)
    inputs=["DSC_1174.JPG","DSC_1206.JPG","DSC_1234.JPG","DSC_1264.JPG"]
    held=["DSC_1188.JPG","DSC_1220.JPG","DSC_1248.JPG","DSC_1278.JPG"]
    eight=["DSC_1174.JPG","DSC_1188.JPG","DSC_1206.JPG","DSC_1220.JPG","DSC_1234.JPG","DSC_1248.JPG","DSC_1264.JPG","DSC_1278.JPG"]
    g4,res4,_=run(BASE/"inputs_bridge4", inputs, "bridge4", model)
    print("RUN_A", json.dumps({k:res4[k] for k in ["wall_s_infer","peak_mem_MiB_infer","gaussian_count","ply_bytes","mean_psnr","mean_l1","width","height"]}))
    # Run B: 8-view
    try:
        g8,res8,_=run(BASE/"inputs_bridge8", eight, "bridge8", model)
        print("RUN_B8", json.dumps({k:res8[k] for k in ["wall_s_infer","peak_mem_MiB_infer","gaussian_count","ply_bytes","mean_psnr"]}))
        # render 4-model gaussians at 8-model heldout poses (indices 1,3,5,7 in eight)
        idx=[1,3,5,7]
        poses8=g8["camera_poses"][idx]; intr8=g8["intrinsics"][idx]
        rgb,depth,alpha=model.render(g4, poses8, intr8)
        rgb_np=rgb.detach().cpu().numpy() if torch.is_tensor(rgb) else np.asarray(rgb)
        if rgb_np.ndim==4 and rgb_np.shape[-1]!=3 and rgb_np.shape[1]==3: rgb_np=np.transpose(rgb_np,(0,2,3,1))
        hm=[]
        for j,i in enumerate(idx):
            p,l=psnr_l1(rgb_np[j], BASE/"inputs_bridge8"/eight[i]); hm.append({"name":eight[i],"psnr_4view_at_heldout":p,"l1":l}); print("HELDOUT 4view", eight[i], p, l)
        # 8-view model at its own heldout views: from res8 metrics indices
        hm8=[{"name":eight[i],"psnr_8view":res8["input_metrics"][i]["psnr"],"l1":res8["input_metrics"][i]["l1"]} for i in idx]
        out={"heldout_from_4view":hm,"heldout_from_8view_own":hm8,
             "mean_psnr_4view_heldout":float(np.mean([x["psnr_4view_at_heldout"] for x in hm])),
             "mean_psnr_8view_heldout":float(np.mean([x["psnr_8view"] for x in hm8]))}
        with open(BASE/"output_bridge4"/"heldout_metrics.json","w") as f: json.dump(out,f,indent=1)
        print("HELDOUT_SUMMARY", json.dumps(out))
    except Exception as e:
        import traceback; traceback.print_exc(); print("RUN_B FAILED", e)
    print("DRIVER DONE")
if __name__=="__main__": main()
