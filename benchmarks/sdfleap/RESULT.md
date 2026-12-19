# SDFleap vs splat2world: RESULT

Licence: SDFleap is under the NVIDIA Source Code License (non-commercial research and evaluation use).

## Verdict

On Skoltech3D dragon, measured with SDFleap's own evaluation (0.5 mm F1, visibility from the 100 input cameras, 0.25 mm voxel sampling), SDFleap's mesh is far more accurate than splat2world's FasterGS + TSDF mesh from the same images and the same COLMAP camera poses: F1 78.99 against 24.51. SDFleap wins on precision and recall by more than 50 points each. splat2world wins on speed and memory: its whole pipeline took 407 seconds and peaked at 4,407 MiB, against 1,702 seconds and 7,327 MiB for SDFleap. Caveats: this is one object scene, the scene class SDFleap is built for; the paper's own Tanks and Temples results are much weaker, so this does not prove SDFleap wins on rooms or buildings. SDFleap's paper numbers were measured on an RTX 5090; everything here was measured on an RTX 4060 Ti 16 GB, where SDFleap auto-selected its low-VRAM mode. The splat2world mesh was evaluated after the pipeline's own Phase 7 cleanup, exactly as the pipeline delivers it; the raw TSDF mesh counts are recorded below.

## Head to head (Skoltech3D dragon, same scan, same eval)

| | SDFleap | splat2world (FasterGS + TSDF) |
| --- | --- | --- |
| F1 at 0.5 mm | 78.99 | 24.51 |
| Precision | 79.73 | 22.63 |
| Recall | 78.25 | 26.72 |
| Wall time, full pipeline | 1,774 s (tool-reported total 1,701.8 s) | 406.8 s (train 248.5 + TSDF 157.1 + cleanup 1.2) |
| Peak VRAM (1 s polling) | 7,327 MiB | 4,407 MiB |
| Mesh vertices / faces | 21,618,380 / 43,215,426 | 295,493 / 555,823 (cleaned) |

Eval script output, exactly as printed:
- SDFleap mesh: `dragon P=79.73 R=78.25 F=78.99 (133 s)`; JSON: precision 79.73273964590882, recall 78.25443145932739, fscore 78.98666918377872, tau_mm 0.5, points 2026188, judgeable 1979942, seconds 132.6.
- splat2world mesh: `dragon P=22.63 R=26.72 F=24.51 (41 s)`; JSON: precision 22.634733027215226, recall 26.715994744485165, fscore 24.506605511283684, tau_mm 0.5, points 2501651, judgeable 2358349, seconds 41.3.

## Environment

- the GPU workstation: NVIDIA GeForce RTX 4060 Ti, 16,380 MiB; driver 595.99.02 (reports CUDA 13.2); system nvcc CUDA 13.0; CUDA 12.8 toolkit also present at <DATA_ROOT>/nvme1/cuda-12.8.
- SDFleap commit: 2f825f54b495c505dc07e8aeb2d8b7c8601c9535. Its setup.sh completed with exit 0; verify printed `sdfleap check OK: numpy 1.26.4 torch 2.11.0+cu128 transformers 5.20.2`.
- splat2world: branch `sdfleap-benchmark` from main at 62760b7. The Mac repo's orchestrator.py, tsdf_mesh.py and shared_parsers.py were used, with gaussio.py and gausscam.py from the splat-packages repo placed beside them (the standalone splat-packages install into the GPU workstation Python that was already an open item).
- Side B environment note: the existing fastergs-env on the GPU workstation lives on the slow coldstore share and copying it ran at about 0.9 MB/s, so a fresh conda env `fgsbench` was built on the fast drive instead, mirroring fastergs-env's recorded package set (torch 2.15.0+cu132, torchvision 0.29.2+cu132, gsplat 1.5.3, open3d 0.19.0, pycolmap 4.2.1). The NeRFICG framework code and the GPU workstation train.py adapter were staged on the fast drive; the adapter's only change is REAL_NERFICG pointing at the staged clone. Framework CUDA extensions were built with the system CUDA 13.0 toolkit (the 12.8 toolkit is rejected by torch 2.15's build check, and one extension compiled against torch 2.8 failed to load with an undefined CUDA symbol, which the torch upgrade fixed). Missing plain dependencies installed as they were named by errors: munch 4.0.0, jax 0.10.2, OpenEXR 3.5.5, and others logged in logs/env-build.log and the install logs on the GPU workstation. gsplat's JIT compiler first detected a wrong architecture (10.1); the TSDF leg was rerun with TORCH_CUDA_ARCH_LIST=8.9 pinned.
- One execution-risk notice fired during the NeRFICG extension installs; per standing instruction it was reported here and the authorized work continued.

## Dataset

Google Drive subset zip download ran at about 450 kB/s (431 MB of 4.76 GB in 12 min) and was abandoned for the README fallback route: `sk3d_fetch.py` for dragon only (105 files, 0.68 GB) plus `sk3d2colmap.py` (100 views, 2357x1946, sparse/0 built in 118 s). The fetch was run through a copy of the script with the mirror list reduced to the Yandex mirror only, because the second mirror (skoltech3d.appliedai.tech) failed every connection and its retries stalled the download; the copy is saved here as sk3d_fetch_yandex.py. SHA-256 read pass over all 105 staged dataset files before claiming. Depth Anything 3 Giant weights: the first in-run download through hf-xet stalled at 2.8 GB; weights were then downloaded with `hf download depth-anything/DA3-GIANT-1.1` with xet disabled into the fast-drive HF_HOME, exit 0, model.safetensors 5,422,814,644 bytes, SHA-256 read pass 1e47a08338ca73a6d6a21d37fd060b26b993b672bc6ddf6295fe474df2592001 (matches the blob hash). The harness sets HF_HUB_DISABLE_XET=1.

## GPU claim

`sdfleap-bench` via gpu-claim.sh at 18:47 MST, released 19:56 MST. Provisional budget 12,288 MiB, solo. Measured peaks: Side A 7,327 MiB, Side B 4,407 MiB, so the standing budget for a repeat of this benchmark is 7,327 MiB. Queue position was behind the 360-JEPA segmentation probe; its claim never appeared in repeated live checks from 17:31 to 18:47 MST. The only claim record present in that window was 360jepa-c, whose training process finished before this claim, and the card was verified idle (317 MiB, no compute processes) at claim time and again after release (272 MiB, 0 percent, no compute processes), well clear of the 23:30 MST SPHERE window.

## Side A: SDFleap

Command: `python scripts/reconstruct.py --scan data/skoltech3d/scans/dragon --config configs/skoltech3d.json --out out/skoltech3d/dragon`
- rc=0, wall 1,774 s. Tool-reported stages: prepare about 28.5 s (total minus train stages), SDF pretrain 20.647 s, background pretrain 6.290 s, rgb 48.121 s, main 1,584.829 s, mesh extraction 13.332 s, total_seconds 1,701.768.
- VRAM mode: `[prepare] vram_mode=low (explicit, gpu=16.0 GiB)` (auto-selected for a 16 GB card). Peak VRAM measured 7,327 MiB.
- Outputs: out/skoltech3d/dragon/mesh.ply (784 MB, 21,618,380 vertices, 43,215,426 faces), mesh_pretrain.ply, final.msgpack.

## Side B: splat2world

FasterGS training through the NeRFICG adapter with the orchestrator's generated config (Colmap dataset on the scan, IMAGE_SCALE_FACTOR 0.5, APPLY_PCA false, 30,000 iterations), then the repo's tsdf_mesh.py (scale 0.5, opacity threshold 0.5, voxel length 0.0, derived as robust extent 8.000 / 512 = 0.01563, truncation 0.06250), then the orchestrator's Phase 7 cleanup on the exported mesh.
- Layout substitution, recorded: work/scene_undistorted is a symlink to the SDFleap scan directory, because its images are already undistorted PINHOLE with sparse/0 poses, so the COLMAP image_undistorter stage has nothing to do. Same images, same poses as Side A.
- Training: done in 248.5 s (orchestrator stage timer). Splat: 102,865 Gaussians, final.ply 24,277,690 bytes.
- TSDF: 157.1 s, 100 views. Raw mesh 350,787 vertices / 615,059 faces. Cleanup 1.2 s: 7,815 components to 2, small-component removal dropped 55,294 vertices / 59,236 faces, no outliers removed. Exported mesh 295,493 vertices / 555,823 faces.
- Peak VRAM measured 4,407 MiB (training leg; the TSDF leg peaked at 486 MiB in its own polling log).

## Where everything lives

- the GPU workstation: <DATA_ROOT>/nvme1/sdfleap-bench (SDFleap clone, data, outputs, logs, claim-record.txt, harness). Side B under <DATA_ROOT>/nvme1/sdfleap-bench/sideb.
- This repo, branch sdfleap-benchmark, folder benchmarks/sdfleap: this file, README.md, and the harness scripts actually used (run_bench.sh, run_sideb.py, run_sideb_tsdf.py, vram_poll.sh, sk3d_fetch_yandex.py).
- Weights, dataset and meshes stay on the GPU workstation only and are not in git.

## Viewer: both dragon meshes published as native mesh scenes (2026-12-15)

The splat viewer (coresapian/splat-viewer, branch feat/mesh-ply-viewer, commits 408011d, 0c5e5ed, bb146f2; deployed to CT 103 on 2026-12-15, previous dist/server backed up at /var/www/splat/backup-20261215-mesh and the catalog at /srv/splat-library/db.json.bak-20261215-mesh) now displays mesh PLY files natively. No conversion, sampling, or simplification was used anywhere in this section: both meshes below are the exact files scored above.

How mesh scenes work: at registration and at the publish endpoint, the PLY header is inspected (server/register.mjs `inspectPly`). A PLY with a face element and no Gaussian properties (f_dc_*, scale_*, rot_*, opacity) is a mesh and registers as catalog `kind: "mesh"`, stored and served as the real PLY; the catalog count field holds its vertex count (taken from the header when not supplied). A Gaussian PLY is still refused as a splat master, exactly as before, and splat scenes behave unchanged (older catalog entries have no kind and default to "splat"). The client renders a mesh scene with three's PLYLoader as a lit neutral-grey MeshStandardMaterial (DoubleSide, hemisphere plus key directional lights added to the viewer scene; splat rendering ignores scene lights), computing vertex normals when the file has none, and frames the camera from the mesh bounding box the same way splat scenes are framed. The library card labels mesh scenes "Mesh" and shows the count as vertices.

Two rendering fixes were needed, both found by live browser checks:
- Double-precision positions: the TSDF mesh is an Open3D PLY with `double` vertices, so PLYLoader produced a Float64Array position attribute, which the WebGPU vertex-format code cannot map; the render call threw on every frame and nothing drew. The client now converts any Float64 attribute to Float32 after parsing (same vertices and faces, standard GPU precision).
- Oversized single buffers: the SDFleap mesh as one geometry needs a 259 MB position buffer and a 519 MB index buffer; WebGPU devices commonly cap one buffer at 256 MB, and the device rejected the index buffer as invalid, so nothing drew. The client now partitions oversized meshes into face-contiguous chunks, each chunk's buffers under the cap (caps used: 3,000,000 unique vertices and 8,000,000 faces per chunk). Every face is in exactly one chunk; vertices shared across a boundary are duplicated per chunk with their full-geometry normals copied. In the live check the SDFleap mesh rendered as 8 chunks totalling 21,681,288 chunk vertices against 21,618,380 original vertices (62,908 boundary duplicates, 0.29 percent), with all 43,215,426 faces drawn.

Published scenes (private, no demo flag, no grants, no shares):
- sdfleap-dragon, "SDFleap dragon - mesh (F1 78.99)": https://splat.coresapian.com/view/sdfleap-dragon — mesh.ply 821,221,281 bytes, 21,618,380 vertices. The file stored on CT 103 hashes to SHA-256 2d63d4929450468a85ae1cd32e9242912a9ea091daa4b384e19a163bbe4e898d, identical to the GPU workstation original above, so the published mesh is byte-for-byte the scored mesh. Published over the extended publish endpoint: the 14 MB class uploads go through the public HTTPS endpoint from the GPU workstation, but Cloudflare refuses request bodies over 100 MB (413), and direct LAN access to CT 103 port 80 times out from the GPU workstation and from the Proxmox host, so this file was transferred to CT 103 through the Proxmox host with hash verification at every hop and published through the same endpoint on the CT's localhost.
- splat2world-tsdf-dragon, "splat2world TSDF dragon - mesh (F1 24.51)": https://splat.coresapian.com/view/splat2world-tsdf-dragon — mesh.ply 14,317,740 bytes, 295,493 vertices, published from the GPU workstation over the public HTTPS publish endpoint, with a thumbnail cropped from the render check below.

Live verification after the final deploy (bundle index-CYW4y9FN.js): the two public demo splats (full-scene-rad, splat2world-output-phase7) still list and load logged out; an existing private splat scene still returns 403 logged out; both mesh scenes return view page 200 with catalog kind "mesh" and the byte counts above, and their meta and files return 403 logged out. Browser render checks (headless Chrome on the Mac, against a staging copy of the same built viewer and the same files): the TSDF mesh renders as a lit grey dragon mesh, and the SDFleap mesh renders in full, framed on its [-1, 1] cube bounds, the dragon visible on its ground plane with the surrounding capture geometry the unmasked reconstruction includes. Render screenshots: ~/workspace/mesh-ply-viewer-evidence/tsdf-dragon-render.png and ~/workspace/mesh-ply-viewer-evidence/sdfleap-dragon-render.png on the Muse VM.

## Viewer fix: the dragon mesh scenes now open on the dragon (2026-12-15)

What was wrong (reported from an iPhone on 2026-12-15: the scenes "need to look like the dragon" and "looks like it didn't work"):

- Orientation: both meshes are stored in the COLMAP scan frame, whose up is -Y. Measured on the ground truth: a base slice perpendicular to -Y has height spread 0.0051 against 0.0081 for the camera-tilted axis, and the mean camera down direction is +0.94 Y. The mesh path added the raw geometry with no transform while the viewer's world is y-up, so both dragons rendered upside down. The splat path never showed this because the Gaussian renderer applies the reconstruction frame's own convention internally.
- Framing: the camera framed the full bounding box. The SDFleap mesh fills its normalized cube with capture surroundings (walls, ground plane), so the dragon sat small in the middle; the TSDF mesh spans about 5.5 units of room with the dragon in the central 1.8.

The fix (coresapian/splat-viewer, branch feat/mesh-ply-viewer, commit 8484b88; server tests 14/14, build and type check clean; geometry and stored files never modified, every face still renders):

- Two catalog display fields, validated and normalized in registerScene, preserved across re-registration, served in the scene meta, and settable at publish time (tools/publish.mjs --orientation / --frame-box, or the X-Orientation / X-Frame-Box publish headers): orientation, a unit quaternion rotating the file frame into the viewer's y-up world (default when absent: the COLMAP convention, a half turn about X), and frameBox, the object's own bounds in file coordinates, which the viewer frames on with the orientation applied and a 15 percent expansion (fallback when absent: the 1st-99th percentile box of the oriented vertex positions).
- Values for the two dragon scenes, derived from the data: the Skoltech3D evaluation maps mesh to ground truth by scale and translation only (no rotation), so the mesh frame and the ground-truth frame share axis directions, and the dragon's up in that frame is -Y. The stored orientation quaternion (x, y, z, w) = (0.800021, 0, -0.599973, 0) is a half turn about X composed with a 73.74 degree turn about Y: it puts up at +Y and the mean camera position at azimuth 45 degrees, elevation 28.7 degrees, matching the viewer's default view direction. Verified numerically on the GPU workstation.
- The frame box is the dataset's own ground-truth bounding box (norm.json gt_bounds, ±0.911 / ±0.404 / ±0.493 in the shared scan frame) expanded 15 percent: [-1.0477, -0.4646, -0.5670, 1.0477, 0.4646, 0.5670]. Both meshes share the scan frame (the evaluation ran the same mapping on the TSDF mesh directly): 53.3 percent of SDFleap vertices and 15.7 percent of TSDF vertices fall inside the ground-truth box, and in both meshes the in-box vertices fill exactly the box extents.

Redeploy: CT 103, with the previous dist and server backed up at /var/www/splat/backup-20261215-framing and the catalog at /srv/splat-library/db.json.bak-20261215-framing; live bundle index-CaEUiDLB.js; both scenes' catalog entries and meta.json files updated with the orientation and frame box; both thumbnails regenerated from the new render checks. One deploy incident: the first restart failed because the transferred files carried Mac permissions (mode 640, owner 501) that the www-data service could not read; ownership and modes were normalized and the service restarted clean.

Verification: render checks in headless Chrome on the Mac against a staging copy of the same built viewer and identical files, 1200x1600 portrait viewport. The SDFleap dragon opens upright, centred, and unmistakably a dragon: horned head, scaled coiled body, on its plate. The TSDF dragon opens upright and centred with the head and coiled body readable on the plate; recognisable, though blobby, which matches its F1 24.51 geometry. Screenshots on the Muse VM: ~/workspace/mesh-ply-viewer-evidence/sdfleap-dragon-framed.png and ~/workspace/mesh-ply-viewer-evidence/tsdf-dragon-framed.png. Live after the deploy: both mesh view pages return 200; private meta and files return 403 logged out; the logged-out library lists only the two public demo splats; a demo splat file serves ranged content (206) logged out; the stored mesh files are untouched (SHA-256 on CT 103 identical to the GPU workstation originals, 2d63d4929450468a85ae1cd32e9242912a9ea091daa4b384e19a163bbe4e898d and 2f10adf6f1c2b6c1880aa9efdfd5ff9c00ee5d969395bf7b2e7583e96c0fef49).

Mobile note: the SDFleap scene cannot realistically load on an iPhone-class device. The file alone is 821 MB to download; in the Mac's desktop Chrome the loaded scene held about 2.0 GB of JavaScript heap and about 3.8 GB resident memory in the renderer process, plus about 1.2 GB in the GPU process, beyond what mobile Safari allows a single page. It loads on desktop-class hardware (verified on the Mac). The TSDF scene is 14 MB and phone-feasible by size; the same orientation and framing fix applies to it.

## Photo colours baked onto derived copies of both dragon meshes (2026-12-15)

The user asked for the dragon textured, and approved baking photo colours onto copies. SDFleap itself outputs geometry only (its mesh.ply stores x, y, z per vertex and nothing else), so the colours were derived here, from the scan's own 100 photos. The scored meshes and their grey scenes are untouched; the coloured files are display copies.

Method (harness/colour_mesh.py in the benchmark working folder on the GPU workstation): for each mesh, vertex normals are computed from the faces; each vertex is projected into all 100 COLMAP cameras of the scan (sparse/0, PINHOLE 2357x1946, the frame both meshes share with the cameras); occlusion is tested with a per-view z-buffer built from the mesh's own vertices at full image resolution (torch scatter amin; a vertex counts as visible in a view when its depth is within 0.01 scene units of the nearest vertex at its pixel); visible samples are averaged weighted by the head-on-ness of the view (dot of normal and viewing direction, floor 0.02). No GPU rasterizer was available in the environment (no pytorch3d, no nvdiffrast), so the z-buffer is the torch scatter method. Vertices seen by no camera are filled with neutral mid-grey (128) and counted.

Coverage:
- SDFleap mesh: 12,132,013 of 21,618,380 vertices coloured (56.12 percent), mean 49.2 contributing views per coloured vertex, max 100. The 9,486,367 grey vertices (43.88 percent) are mostly the surrounding capture-cube geometry whose surfaces face away from the cameras, plus undersides. 328,235 unique colours; mean colour of coloured vertices (70.5, 54.0, 47.9), the warm copper of the dragon and its dark table. Coloured file: 886,076,481 bytes, SHA-256 60d10d6d481b7fa29f37e06bee84cc048c098ee03890d040c4160994a043507e. GPU run under claim sdfleap-colour, measured peak VRAM 5,556 MiB (provisional budget was 6,144 MiB; the standing budget is now the measured peak).
- TSDF mesh: 240,988 of 295,493 vertices coloured (81.56 percent), mean 60.4 contributing views, 54,505 grey (18.44 percent, undersides and the fused room geometry facing away). 30,868 unique colours. Coloured file: 15,204,252 bytes, SHA-256 d8d30acf42cae300b65d114e2ce148e1404208f5e32b984942cb3686e85f936c. This one ran on CPU while the card was held by another job.

Geometry verification (harness/verify_colour.py): for both coloured files, vertex count and face count match the source, the x, y and z position arrays are numerically identical element for element, and the face arrays are identical. Only red, green, blue unsigned-byte properties were added. Misprojection check: point-splat renders of the coloured meshes from scan cameras 0, 33 and 66 land the copper on the dragon and the near-black of the photos' backdrop on the table and surroundings, matching the source photos; no colour smearing onto the walls or plate beyond what the photos show, no rainbow noise.

Viewer change (coresapian/splat-viewer, branch feat/mesh-ply-viewer, commits 588353f and 649eb64; build and type check clean; the one failing server test is the pre-existing 20-byte placeholder SPZ fixture, unrelated): a mesh PLY carrying vertex colours now renders with them (white base colour, vertexColors on, same lighting); a mesh without a colour attribute keeps the grey clay material exactly as before. The oversized-mesh chunker copies the colour attribute into each chunk in its own storage type with its normalized flag kept: PLYLoader stores unsigned-byte colours as a normalized Uint8 attribute, and the first version of the chunk copy rewrote them as plain floats, which fed the shader values up to 255 and blew the SDFleap dragon out to white in the first staging check. The TSDF mesh (not chunked) rendered correctly throughout, which is what isolated the bug. Fixed, re-checked, redeployed (CT 103 backups /var/www/splat/backup-20261215-colour and backup-20261215-chunkfix; live bundle index-C9CC23OL.js).

Published scenes (private, no demo flag, no grants; orientation and frameBox copied from the corresponding grey scenes, so they open framed on the dragon identically):
- sdfleap-dragon-coloured, "SDFleap dragon - mesh with photo colours (same geometry, F1 78.99)": https://splat.coresapian.com/view/sdfleap-dragon-coloured — 886,076,481 bytes. The 886 MB HTTP publish could not be used: on CT 103 (1 GB of memory) the streamed upload is OOM-killed partway (the 821 MB grey file had squeaked under the same limit), for both a Python and a curl client, including under a detached systemd unit that systemd reported as oom-kill. The file therefore travelled the GPU workstation to this VM to the Proxmox host to CT 103 with SHA-256 verified identical at every hop (60d10d6d... above), and the scene was registered on the CT by calling the server's own registerScene (the same call the publish endpoint makes at final) on the staged file. The stored file on CT 103 hashes to the same 60d10d6d..., identical to the GPU workstation copy.
- splat2world-tsdf-dragon-coloured, "splat2world TSDF dragon - mesh with photo colours (same geometry, F1 24.51)": https://splat.coresapian.com/view/splat2world-tsdf-dragon-coloured — 15,204,252 bytes, published from the GPU workstation over the public HTTPS publish endpoint; stored file on CT 103 hashes to d8d30acf..., identical to the GPU workstation copy.

Render checks (headless Chrome on the Mac against a staging copy of the same built viewer, identical files, stub auth): the TSDF coloured scene shows the copper dragon on the black table and backdrop, the blobby fused surroundings near-black as in the photos; the SDFleap coloured scene (after the chunk fix) shows the copper dragon, scaled and detailed, on its black plate, with the grey un coloured support geometry below the plate, which is the part no camera sees. Screenshots on the Muse VM: ~/workspace/mesh-ply-viewer-evidence/sdfleap-dragon-coloured.png and ~/workspace/mesh-ply-viewer-evidence/tsdf-dragon-coloured.png; each is also its scene's thumbnail. Live after publish: both coloured view pages return 200; their files return 403 logged out; the logged-out library still lists only the two public demo splats; the two grey scenes are unchanged (view pages 200, stored files still hashing to 2d63d492... and 2f10adf6...).

The coloured files are display copies. The scored meshes remain the grey originals above; F1 78.99 and F1 24.51 were measured on those, not on the coloured copies (whose geometry is verified identical, so the scores describe the same shapes).
# Large scene: Tanks and Temples Barn

Licences: Tanks and Temples data is provided by the Tanks and Temples benchmark (Intelligent Systems Lab, Knapitsch et al.) for research use; the GOF package is from ZehaoYu/gaussian-opacity-fields on Hugging Face. SDFleap's licence line is at the top of this file.

## Dataset

- GOF package: `TNT_GOF.zip` (7,633 MB) from the Hugging Face dataset ZehaoYu/gaussian-opacity-fields, downloaded over the resolve CDN link. Only the Barn scene was extracted (the zip holds all six training scenes), giving `data/tnt/Barn/` in the SDFleap clone: 410 images and GOF's COLMAP model in `sparse/0` (single PINHOLE camera, 1954x1090), plus GOF's own `Barn_COLMAP_SfM.log`.
- Ground-truth companion files from tanksandtemples.org, downloaded with gdown 6.5.2 (installed into the sdfleap env for this) from the per-file links: `Barn_COLMAP_SfM.log` (camera poses), `Barn_trans.txt` (alignment), `Barn.json` (crop file). The laser ground-truth point cloud itself is a separate, harder story; see the evaluation section below. The official log was renamed to `Barn_COLMAP_SfM.log.official` before copying in, so GOF's log was not overwritten; the two logs have different MD5 hashes (GOF f6d2bcd8b31fbe611536094183d12288, official 04470da69984417d2eb5b13029805864), confirming they are genuinely different files.
- The binary COLMAP model was converted to TXT in place with `colmap model_converter --output_type TXT`, per the SDFleap README.
- Byte verification before claiming: SHA-256 read pass over all 424 staged files (410 images, 9 sparse model files, 5 ground truth / log files), recorded in `barn/input-sha256.txt` on the GPU workstation; 1.9 GB total. The COLMAP model registers exactly the 410 staged images.
- The `tnteval` environment was installed with `./setup.sh --tnt-eval-only` (exit 0) for the evaluation.

## GPU claim

`sdfleap-bench-barn` via gpu-claim.sh at 07:21 MST on 2026-12-15 (10 hour window), after a fresh live check: claims folder empty, card idle at 274 MiB, no compute processes, SPHERE driver not running. Provisional budget 12,288 MiB, solo; the large configuration was unmeasured, so the dragon peak does not carry over. Measured peaks are recorded per side below and replace the provisional budget.

## Side A: SDFleap (Barn)

Command: `python scripts/reconstruct.py --scan data/tnt/Barn --config configs/tnt.json --out out/tnt/Barn`
- rc=0, wall 6,917 s. Tool-reported stages: pretrain 20.399 s, background pretrain 6.661 s, rgb 39.199 s, main (200,000 steps) 6,706.233 s, mesh extraction 0.153 s, total_seconds 6,818.190 (the remainder, about 46 s, is the prepare stage: Depth Anything 3 inference over the 410 views, free-space carving and Poisson reconstruction).
- VRAM mode: `[prepare] vram_mode=low (explicit, gpu=16.0 GiB)`, the same in the DA3 and train stages (auto-selected for a 16 GB card). Peak VRAM measured 7,489 MiB (1 s polling).
- Outputs: out/tnt/Barn/mesh.ply (138,033 vertices / 275,680 faces, at the config's mesh_res 512 over the full scene cube), mesh_pretrain.ply (60,831 / 121,596), final.msgpack. The evaluation below re-extracts the mesh from the snapshot over the ground-truth cube at resolution 2048 (scripts/eval_tnt/extract.py), which is the number that counts.

## Side B: splat2world (Barn)

FasterGS training through the NeRFICG adapter with the orchestrator's generated config (Colmap dataset on the Barn scan, IMAGE_SCALE_FACTOR 0.5, 30,000 iterations), then the repo's tsdf_mesh.py, then the orchestrator's Phase 7 cleanup on the exported mesh. Layout substitution as on dragon, for the same reason: GOF's sparse/0 model is a single PINHOLE camera (1954x1090) over undistorted images, so work-barn/scene_undistorted is a symlink to the scan directory. Same images, same poses as Side A.
- Training: 202,747 Gaussians at initialisation, 880,827 in the final splat. Wall about 391 s from file timestamps (config written 09:21:55, final.ply 09:28:26); the trainer self-reported peak 1.17 GiB allocated. Whole-card 1 s polling peaked at 1,813 MiB on the training leg.
- The first TSDF attempt failed before starting: the harness shell did not have the fgsbench env bin on PATH, so torch's JIT loader could not find ninja (`RuntimeError: Ninja is required to load C++ extensions`). Rerun as run_sideb_tsdf_barn.py with the env bin on PATH and TORCH_CUDA_ARCH_LIST=8.9 (the pin the dragon TSDF leg needed): TSDF 110.4 s, cleanup 0.75 s, TSDF-leg polling peak 723 MiB.
- Raw TSDF mesh: 958,586 vertices / 1,339,384 faces. Cleanup: 58,851 components to 7; outlier removal dropped 60,806 vertices, small-component removal dropped 410,952 vertices. Exported mesh: 486,828 vertices / 851,529 faces.
- Side B peak VRAM overall: 1,813 MiB.

## Evaluation

### The ground-truth problem (found and fixed 2026-12-15)

The first Side A eval run completed and printed `Barn tau=0.01 P=0.0001 R=0.0000 F=0.0000`. That zero was a data error, not a measurement, and it is not recorded as a result. Diagnosis, in order:
- The `Barn.ply` first staged (288 MB, from the tanksandtemples.org "Results on Training Data" table's Reconstruction link) is the organisers' COLMAP dense reconstruction point cloud, not the laser-scanned ground truth. The SDFleap README's ground truth is the training-data ground-truth package (the `trainingdata` / meta_train zip), whose `Barn.ply` is the laser scan.
- A nearest-neighbour probe confirmed nothing aligns with the wrong file: with the eval's own gof_to_gt transform, median mesh-to-"GT" distances were 16.6 m (Side B) and 9.8 m (Side A); with the inverse transform, 3.8 m and 3.0 m. Neither is an alignment; the file is simply the wrong point cloud.
- Both direct Drive routes to the real ground truth were quota-blocked by Google for hours: the meta_train zip (the file the Neuralangelo and CLMAP docs point at) returned "Too many users have viewed or downloaded this file recently", and the single-scene ground-truth file failed public-link retrieval. A retry loop (harness/gt_retry.sh) retried both every 10 minutes; attempts 1 to 20+ all failed the same way (logs/gt-retry.log). Hugging Face mirrors of Tanks and Temples were checked (hongliu6, alexxxcr, nvs-bench, PhucInAI, ShawnHugging) and Zenodo and ModelScope were searched; all hold image sets and COLMAP models only, no laser ground truth.
- The route that worked: the meta_train zip was copied into a Google Drive account (a copy is a new file, so the original's download quota does not apply) and the copy was downloaded instead. The 6,253,118,539-byte download dropped its connection at 3,805,542,917 bytes, but the zip stores Barn first, so every Barn entry was complete in the partial file. The six Barn files were extracted by parsing the zip local headers directly, and every file's CRC32 was verified against the archive's own checksum before use. `Barn.ply` from the package: 344,152,660 bytes, 12,746,387 points, SHA-256 57366de305144818c3f60a7776602cdda615fabc17b6865d9d1291b57fb18dcc (identical on the download machine and on the GPU workstation after transfer). The package's `Barn_trans.txt` and `Barn.json` are byte-identical to the ones staged earlier, and its `Barn_COLMAP_SfM.log` has the same MD5 as the staged `Barn_COLMAP_SfM.log.official`, so only `Barn.ply` had been wrong. The wrong point cloud was moved out of the scan folder to barn/gt-dl/Barn-colmap-reconstruction.ply so it cannot be picked up as ground truth again. The Drive copy was trashed after the transfer verified.
- Alignment was verified before evaluating, with the eval's own gof_to_gt (scripts/eval_tnt/align.py): GOF sparse points under the transform sit a median 0.108 m from the laser scan (the mean is much larger because COLMAP points include distant background the laser scan does not cover). Restricted to vertices inside the ground-truth bounds, Side A's mesh sits a median 0.040 m from the scan and Side B's a median 0.171 m, so both meshes are in the frame the eval expects.
- Because the cube in extract.py is built from the ground-truth bounds, both mesh_gof.ply files produced against the wrong file are void; they were kept under the name mesh_gof_wronggt.ply and regenerated as below. The GPU claim was released while waiting for the ground truth and re-taken briefly (fresh live check first) for the Side A extract.

### Extracts (against the real laser ground truth)

- Side A: `python scripts/eval_tnt/extract.py --run out/tnt/Barn --gt_root data/tnt`, rc=0, wall 12 s, peak VRAM 2,908 MiB (1 s polling). Printed `Barn: 40330287 faces`; mesh_gof.ply is 20,182,272 vertices / 40,330,287 faces.
- Side B: harness/run_sideb_extract_barn.py (the geometrically identical cube crop of the cleaned TSDF mesh; it needed shapely, mapbox-earcut and rtree installed into the sdfleap env, and its cube-crop self-test passes). Cropped mesh: 30,335 vertices / 56,864 faces. The contrast is the finding in miniature: inside the ground-truth cube, Side B's TSDF mesh has very little geometry.

### Scores (scripts/eval_tnt/run_eval.py, tnteval env, unchanged)

The eval JIT-builds the nvdiffrast torch extensions on first use; in a non-activated shell that needs the env bin on PATH (ninja), CUDA_HOME=/usr/local/cuda (system CUDA 13.0), and CPATH/LIBRARY_PATH covering the env include and lib dirs (EGL headers and libEGL for the GL plugin). With those set, both runs completed. Side B's first attempt died at 13:41 when the tmux server exited mid-scan (its socket vanished; no error in the eval itself) and was rerun in a fresh session.

- Side A (SDFleap): `Barn tau=0.01 P=0.3542 R=0.3633 F=0.3587`, rc=0, wall 547 s. tnt_eval.json: precision 0.3542, recall 0.3633, fscore 0.3587 (full precision 0.3587087739604336).
- Side B (splat2world): `Barn tau=0.01 P=0.0860 R=0.0580 F=0.0692`, rc=0, wall 1,385 s. tnt_eval.json: precision 0.0860 (0.08596623243412697), recall 0.0580 (0.057964957439633), fscore 0.0692 (0.06924182324429212).

### Barn head-to-head

| | SDFleap | splat2world |
| --- | --- | --- |
| F1 (tau 0.01) | 0.3587 | 0.0692 |
| Precision | 0.3542 | 0.0860 |
| Recall | 0.3633 | 0.0580 |
| Wall time, reconstruction | 6,917 s | about 502 s (train 391 + TSDF 110 + cleanup 0.75) |
| Peak VRAM | 7,489 MiB | 1,813 MiB |
| Mesh in the GT cube | 20,182,272 v / 40,330,287 f | 30,335 v / 56,864 f |

On Barn the dragon ordering holds and widens: SDFleap's F1 is about 5.2 times splat2world's (on dragon it was about 3.2 times). The mechanism is visible in the cube counts: the TSDF fusion of the FasterGS splat covers the barn itself very thinly (56,864 faces inside the cube, recall 0.058), while SDFleap's signed-distance field fills the cube with a dense surface. Both scores sit well below the paper's Barn numbers, which were produced on an RTX 5090 with the full training budget; here SDFleap ran in its low-VRAM mode on a 16 GB RTX 4060 Ti. Caveats: one scene; both sides share GOF's COLMAP model as poses; the eval's own ICP refinement and virtual-scan sampling are part of both numbers.
