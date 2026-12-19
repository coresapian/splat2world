# ARC3D's build-audit-fix loop mapped onto InstanceRecon per-object completion

Design note, paper only. No code, no run, no downloads.
Written 2026-12-03 from ARC3D (Ugrinovic, Ma, Shiratori, Kitani, Carnegie Mellon University, arXiv 2612.02599) and the existing splat2world InstanceRecon stage records.

## What this note is for

ARC3D reconstructs outdoor driving scenes with a large language model agent in a loop: measure each object with a fixed toolkit, write a short list of values (a specification) for that object, let a deterministic builder turn the values into a complete mesh, audit the built scene with hard physical checks and image-alignment feedback, then fix only the specification values and repeat.

InstanceRecon, the splat2world stage that splits a reconstructed scene into separate objects, already has the first half of that shape and is missing the second half. Its decomposition and its TRELLIS.2 completion step produce per-object results and record agreement numbers, but nothing loops back, fixes a failing object, or blocks delivery of an object that failed its checks. The final TRELLIS.2 batch shows why that matters: 46 of 46 objects completed, but 23 of 46 contradicted the measured mesh and 0 of 46 generated meshes were watertight. Under an ARC3D-style gate, those 23 would not have been delivered as accepted completions. They would have gone back for a fix attempt, and then been delivered labelled as failed if the fix did not pass.

This note maps each ARC3D piece onto its InstanceRecon equivalent, states what a fix iteration may and may not change, and names the gaps where the mapping does not hold.

## Standing rules that govern the mapping

These are the maintainer's rules for InstanceRecon completion. The loop design does not weaken any of them.

1. The measured mesh is never overwritten. Completion is a separate, clearly named step after decomposition, and its output lives in its own folder.
2. Generated geometry is labelled as generated in the file layout and in the metadata, not only in a log line.
3. Every completed object is verified against the views that were actually seen, and the agreement numbers are reported.
4. Completion quality is reported honestly, including negative results. A generated object that disagrees with the measured mesh is recorded as contradicting it, not quietly accepted.

## The mapping

### Inputs

- ARC3D: calibrated multi-view video, LiDAR scans, ego poses and camera calibration from a driving rig.
- InstanceRecon: iPhone video, camera poses and intrinsics from COLMAP (the pipeline that recovers camera positions and lens parameters from the images), and depth rendered from the trained FasterGS Gaussian splat. As originally drafted, there was no LiDAR. the maintainer decided on 2026-12-03 to integrate LiDAR as well, and picked the phased source plan the same day: start with the iPhone's built-in LiDAR only, measure the audit's LiDAR agreement numbers on real captures, and buy a dedicated external scanner only if those numbers show the phone sensor is the limiting factor. The full design is in the LiDAR integration section below; in short, the reference capture device, the iPhone 15 Pro Max, already carries a LiDAR scanner, so phase one is a capture-format change, not a new sensor purchase.

### Listing the objects (ARC3D: scene perception)

- ARC3D: the agent inspects the frames and lists every object, then parallel sub-agents handle buildings, vehicles, and street objects.
- InstanceRecon equivalent: already built. Segmentation masks are predicted with SAM (Segment Anything Model) on the posed, undistorted images, lifted into 3D using the splat's rendered depth, associated across views, and split into separate objects by connected-component extraction after per-volume TSDF fusion (TSDF, truncated signed distance function, is the method that fuses many depth images into one mesh). No agent is needed for this step, and none is proposed. The object list is a measured output, not a judgement call.

### The toolkit (ARC3D: measurement tools the agent calls)

- ARC3D: predefined tools measure a building's footprint and height from LiDAR, segment anything the agent names with SAM 3, build a vehicle mesh with SAM 3D, and fill depth where LiDAR has no returns with MapAnything.
- InstanceRecon equivalent: the measurement tools already exist as pipeline stages, they are just not packaged as callable tools with a shared report format. They are: COLMAP sparse points and poses, gsplat rendered depth and opacity from the trained splat, the per-object measured TSDF mesh and its statistics (bounding box, extent, surface coverage per view), and MapAnything run strictly in multi-view stereo mode from images plus COLMAP intrinsics and poses, as an independent cross-check only, under the maintainer's standing restrictions for it. What the mapping adds is packaging: each measurement returns a named value with its source and confidence, so the audit and the fix step can cite it.

### The specification (ARC3D: a short list of values per object)

- ARC3D: one specification file per object holding the values that determine its shape and placement, for example footprint, height and facade appearance for a building. Every edit creates a new version of the specification, and a separate recipe file selects which version of each object goes into a given build.
- InstanceRecon equivalent: a per-object completion specification, versioned the same way, holding only values the completion step is allowed to act on:
  - Object identity: instance identifier, and a pointer (file path plus checksum) to its measured mesh.
  - Conditioning: which seen view or views condition the generation (the current step already ranks views and, in one recorded case, succeeded from the second-ranked view), and the mask used.
  - Generation settings: TRELLIS.2 resolution tier and seed.
  - Alignment: the transform and single scale that register the generated object onto the measured mesh, with the alignment residual recorded next to them.
  - Acceptance state: not yet audited, accepted, fix requested, or failed, with the audit report version that decided it.
- The specification never holds geometry. Geometry lives in exactly two places: the measured mesh (read-only to this step) and the generated output file (labelled generated).

### The builder (ARC3D: deterministic builder)

- ARC3D: a deterministic builder converts specifications into a Blender scene. The agent never writes builder code. Because the builder generates each object in full from its values, unobserved parts exist by construction.
- InstanceRecon equivalent, with an honest difference: there are two builders, and only one is deterministic. The measured builder is the existing per-volume TSDF fusion, which is deterministic and produces the measured mesh. The completion builder is TRELLIS.2 generation from a single conditioning image, followed by alignment to the measured mesh. TRELLIS.2 is a generative model, not a parametric builder: the same specification values do not guarantee the same mesh the way ARC3D's procedural building generator does, although the recorded batch was reproducible at a fixed seed (45 of 46 objects reproduced their earlier numbers exactly on re-run). The mapping therefore treats the completion builder as fixed code with versioned inputs, never edited by the loop, and treats its output as a proposal that the audit must pass, not as a result.

### The audit (ARC3D: hard checks plus alignment feedback)

- ARC3D: hard pass-or-fail checks gate delivery, for example vehicles resting on the road and no objects intersecting. Softer checks report alignment with the input frames. Failures are compiled into a structured report (problems.md), worst first, each with its typical cause and usual fix, plus side-by-side preview renders for the errors numbers cannot catch.
- InstanceRecon equivalent, per object, in three groups:
  - Integrity checks (hard): the measured mesh file is byte-identical before and after the run (checksum comparison); the generated file exists, is non-empty, and is stored under the generated label; the specification's recorded alignment matches the transform actually applied.
  - Agreement checks (hard, these are the existing verification, promoted to a gate): rendered depth of the generated object against the measured mesh across the seen views, reported as median depth difference against the existing tolerance (0.4264 scene units, defined as twice the 0.213 voxel length); the contradicts-measured flag; watertightness of the generated mesh. On the recorded batch these numbers were a report. In the loop they become a verdict.
  - Plausibility checks (soft, reported, not gating on their own): intersection of the completed object with neighbouring objects, floating or sunk placement relative to the object's own measured part, and side-by-side renders from the seen cameras beside the source frames for a visual spot check.
- The audit output is a per-object report in the ARC3D problems.md style: failing checks first, each with the measured values, the likely cause (for example wrong conditioning view, scale drift in alignment, generation diverging from the measured part), and the fix the next iteration is allowed to try.

### The fix step (ARC3D: adjust specification values only)

A fix iteration may change, through a new specification version:

- The conditioning view (next-ranked seen view) or the mask.
- The generation seed or resolution tier.
- The alignment transform and scale, re-derived from the measured mesh.
- The acceptance state, including marking the object failed and delivering it as a labelled failed completion.

A fix iteration may not change:

- The measured mesh, in any way, including smoothing, hole filling, or re-fusion with different settings to make agreement easier.
- The builder code, neither the TSDF fusion nor the TRELLIS.2 wrapper.
- The tolerance or any audit threshold, to make a failing object pass.
- The generated label, the folder layout, or the recorded agreement numbers of an earlier version. Earlier versions stay on record; the recipe selects the current one.

The loop stops per object when the audit passes, when the iteration budget is used up (ARC3D uses at most 5 build-audit-fix rounds per scene; per object, a smaller budget of 2 to 3 attempts fits the recorded cost of about a minute per object), or when a fix attempt produces the same failing numbers as the previous one, which is the recorded behaviour of a deterministic-seed re-run and means another identical attempt buys nothing.

### Delivery

- ARC3D: the final scene is rendered from the input cameras and packaged with its video.
- InstanceRecon equivalent: the scene package keeps three clearly separated parts: the measured scene mesh, the per-object measured meshes from decomposition, and the per-object completed meshes, each labelled generated, each carrying its final specification version and its audit verdict. An object with no passing completion is delivered as its measured mesh only, with the failed audit report attached. Nothing in delivery merges generated geometry into a measured file.

## LiDAR integration (added 2026-12-03, on the maintainer's decision)

### Why

The audit in this mapping has a structural weakness without LiDAR: it checks the generated object and the measured mesh against depth rendered from the same trained splat that produced the measured mesh. A systematic splat error (a sunken flat roof, a wavy low-texture wall, the fog-depth failure already recorded in the SPHERE smoke test, where a mesh scored far worse than its own splat) can pass an audit that shares its source. ARC3D does not have this problem because LiDAR measures the scene independently of the images. LiDAR integration is what buys that independence here.

### Source

The default source is the LiDAR scanner already in the reference capture device, the iPhone 15 Pro Max. Its measured characteristics, from Apple's specification and peer-reviewed evaluation, set what it can and cannot do for this pipeline:

- What an app receives is not raw laser returns. Through ARKit (Apple's augmented reality framework) the app gets a processed depth map of 256 by 192 pixels per frame, in metres, with a per-pixel confidence value, plus a smoothed version of the same map. The depth is Apple's own fusion of the laser, the cameras, and the motion sensors.
- Range: Apple specifies the scanner measuring distance up to 5 metres. Independent work finds recorded depth error growing sharply beyond that, reaching 20 to 54 centimetres at 5 to 7 metres in one room-scanning study.
- Accuracy: a peer-reviewed comparison across iPhone models measured the iPhone 15 Pro's LiDAR point clouds at about 2.06 centimetres root mean square error against known validation shapes, at distances up to 3 metres, with a dedicated handheld scanner at roughly a tenth of that error.
- Consequence: iPhone LiDAR is a centimetre-class, near-range anchor. It is strong evidence for scale, floor position, and object agreement within about 3 metres, weak evidence at 5 metres, and no evidence beyond it. The audit must weight it by its confidence map and its range, never treat it as uniform truth.

A dedicated external scanner (a terrestrial laser scanner or a handheld simultaneous localisation and mapping scanner) would be roughly ten times more accurate and far longer range, at the cost of a second device, a separate capture pass, and a registration problem of its own (aligning the scanner's coordinate frame to the phone's). Under the maintainer's phased decision it is phase two, and it is gated on evidence, not on a date: after the first real captures run through the audit, the numbers that decide it are reported to the maintainer, namely the share of audited objects that had enough held-out LiDAR coverage to be checked at all, the median absolute depth difference between the held-out LiDAR frames and the measured mesh within 3 metres, and the rate at which LiDAR and splat depth disagreed beyond threshold. If coverage is the failure (objects too far away or too large for a 5 metre sensor), or if the LiDAR-versus-mesh differences sit at the sensor's own noise level so the audit cannot separate a bad mesh from a noisy sensor, the phone sensor is the limiting factor and the external purchase comes back to the maintainer with those numbers attached. If the numbers show the audit can separate good objects from bad ones, no purchase is needed. No scanner is bought before that report.

### What the capture must record

Existing splat2world captures are plain video and contain no LiDAR data, so this integration only applies to new captures. Per frame, alongside the video frame, the capture records and keeps (per the maintainer's standing rule to save all intermediary files, not just final outputs):

- The ARKit depth map (unsmoothed) and the smoothed depth map, as separate files.
- The depth confidence map.
- The ARKit camera pose (position and orientation in the ARKit world frame) and the camera intrinsics for that frame.
- A timestamp that ties the depth frame to the video frame.

Capture can be through a capture app that records these streams (our own SiteReConstruction app is the natural home, since it is already our iOS capture app on TestFlight), or an existing recorder that exports all of the above. A recorder that exports only a finished mesh does not meet this specification, because the audit needs the per-frame depth and confidence, not a fused result it cannot inspect.

### The four roles LiDAR plays in the pipeline

1. Metric scale anchor. COLMAP reconstructions are in arbitrary units until scaled. LiDAR depth is in metres, so aligning the LiDAR points to the COLMAP sparse points gives the scene its scale from a sensor measurement, with one single global scale applied, computed with a robust estimator over high-confidence, non-edge pixels. This replaces scale estimation from the splat's own depth, and follows the same pattern the maintainer set for MapAnything validation: one global scale only, relative error for comparisons, pixels near high depth gradients excluded (LiDAR depth smears across object edges, so edge pixels are the least trustworthy in both systems).
2. Fusion input to the measured mesh. LiDAR depth frames, masked by confidence and range (full weight under 3 metres, tapering to zero at 5), are a second depth source for the TSDF fusion alongside splat-rendered depth. Where the two disagree beyond a threshold, the pixel is flagged in the run record rather than silently averaged: disagreement between an image-derived depth and a sensor depth is exactly the floater and fog signal the SPHERE smoke test was missing.
3. Independent audit reference, from held-out frames. A fixed subset of LiDAR frames (for example every fifth depth frame) is never used in fusion, in scale estimation beyond the global scale, or in training. The audit renders each audited object into those held-out frames and compares against the LiDAR depth directly. This is the ARC3D role: a check whose evidence does not come from the thing being checked. The per-object specification records which frames were held out, so the audit's independence is inspectable, not asserted.
4. Ground and contact reference. ARC3D's hardest checks are ground-contact checks, and they need a ground surface measured independently of the reconstruction. LiDAR points classified as floor (lowest consistent surface under the capture path) give that surface. The audit's soft plausibility group gains one hard check: a completed object resting more than a set distance above, or sunk below, the LiDAR floor surface fails, the same shape as ARC3D's 0.1 metre ground-contact rule, with our threshold set from the LiDAR accuracy at that range rather than copied from ARC3D's number.

### What LiDAR does not fix

- Coverage: a walk-through capture only gets LiDAR returns where the phone pointed, within range. Objects across a large room or across a construction site may have no LiDAR evidence at all; for those objects the audit falls back to the splat-based checks, and the audit report must say which evidence each object was actually checked against.
- Resolution: at 256 by 192, a small object a few metres away may carry only a handful of real depth samples. LiDAR agreement for small or distant objects is a coarse size and position check, not a surface check.
- Materials: dark, shiny, and transparent surfaces return poor or no LiDAR depth, the same surfaces that trouble the splat, so independence is weakest exactly where both systems struggle.
- Old captures: no existing video capture gains anything. The benefit starts with the first capture recorded in the new format.

## Gaps, stated honestly

1. Plausible is not measured. ARC3D completes a building's roof and rear from the agent's knowledge of how buildings are built. That geometry is an informed guess, and ARC3D's own evaluation can only check it against map footprints and heights, not against the real hidden surface. The same holds here, more strongly: TRELLIS.2 invents the unseen side of an object from one image. The audit can verify the generated object only where the measured mesh and the seen views cover it. The unseen part is unverifiable by construction, which is exactly why the generated label and the never-overwrite rule exist.
2. LiDAR independence is partial, and has to be protected by design. With the LiDAR integration below, depth gains a sensor measurement that does not come from the images or the splat, which breaks the shared-error problem for depth and gives the scene a true metric scale. Two shared-error paths remain. First, pose error: if LiDAR depth is projected into the scene using COLMAP poses, a pose error moves the LiDAR points and the splat together, so the capture also records the ARKit camera poses as a second, independent pose source to cross-check against. Second, fusion contamination: LiDAR frames that were fused into the measured mesh cannot then audit that same mesh independently. The integration therefore holds out a subset of LiDAR frames for audit only. iPhone LiDAR is also a coarse, short-range sensor (see the integration section), so it anchors scale, ground contact, and near-range agreement; it does not turn the audit into survey-grade verification.
3. The agent itself is not mapped. ARC3D's loop is driven by a frontier large language model (Codex with GPT-6 Astra) at about 48 million tokens and about 66 minutes per scene. Nothing in this mapping needs an agent: the object list, measurements, audit checks, and allowed fixes above are all deterministic pipeline steps, and the fix choices are a short enumerated list. Adding an agent would add cost and run-to-run variance (ARC3D lists reliance on a frontier model it does not control as its first limitation) for judgement calls this pipeline does not have.
4. Domain difference. ARC3D's objects are driving-scene categories with strong regular shapes, and its hard checks are driving checks (road contact, vehicle collisions). InstanceRecon's objects are whatever a captured scene segments into, including partial and irregular objects where contact and intersection checks are weaker evidence. The plausibility group above is soft for that reason.
5. Scale and units. ARC3D works in metres from LiDAR. splat2world tolerances are in scene units tied to the voxel size. Audit numbers must never be quoted across the two systems as if they were the same unit.

## Bottom line

Adopt the loop shape, not the agent: versioned per-object specifications, a fixed builder the loop cannot edit, an audit that gates delivery instead of only reporting, a fix step restricted to specification values, and delivery that keeps measured and generated geometry separate and labelled. Add LiDAR as the audit's independent evidence: metric scale from the sensor, a second depth source in fusion with disagreements flagged rather than averaged, ground contact checked against a LiDAR floor, and a held-out set of LiDAR frames that audit the result without having built it. That shape directly addresses the recorded weakness of the current completion step, which is not that it fails (23 of 46 contradicting is a quality result worth having on record) but that failure currently changes nothing: no retry, no gate, no difference in what gets delivered. Building any of this is a separate decision and a separate task. This note authorises nothing.
