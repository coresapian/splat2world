# First real LiDAR capture: run sheet

For the one open step in the ARC3D LiDAR work: prove the phase 1 capture mode on a real phone. Everything here is taken from the phase 1 spec (`LiDAR-capture-format-phase1.md`), the mapping note (`ARC3D-audit-loop-InstanceRecon-mapping.md`), and the build report for commit `549b7f4`. Nothing here is guessed.

## The build

- Repo on the Mac: `SiteReConstruction/openspace-phone-clone`, app code in `app/ios/SiteLens`.
- Branch: `lidar-capture-phase1`, commit `549b7f447ed1c55989491b9b001264f6656e1b28`, pushed and remote verified. Main is untouched.
- Run that branch build to your iPhone 15 Pro Max the way you normally run a development build. This branch is not on TestFlight; the TestFlight build is from main.
- In the app, pick the LiDAR capture mode, the third segment in the capture picker. If the app says LiDAR is unavailable, stop: that means the device does not report support for sceneDepth plus smoothedSceneDepth. That should not happen on the 15 Pro Max.

## The capture

- About 30 seconds, in a room, walking slowly.
- Keep the things you want checked within 5 metres, and ideally under 3 metres. That is the sensor's useful range: about 2 cm error up to 3 metres, error growing sharply past 5 metres.
- Keep the floor in view for part of the walk. The floor is what the ground-contact check will use later.
- Include a few distinct objects, not just bare walls.
- Dark, shiny, and transparent surfaces return poor or no LiDAR depth, so do not make one of those the only subject.
- Good light. The RGB frames come from the ARKit captured image, not the 4K video stream walk mode uses, so do not judge the capture by photo quality against a walk capture.

## After the capture

One capture is one folder in the app's Documents, with this layout:

```
<capture-name>/
  manifest.json
  rgb/frame_000001.jpg ...
  depth/frame_000001.depth ...
  depth_smooth/frame_000001.depth ...
  confidence/frame_000001.conf ...
  poses.json
```

Check these before sending anything:

- `manifest.json` is present and names the device, app version, start time, frame count, depth size (256 by 192), the held-out rule, and a SHA-256 checksum per file.
- Frame counts match across `rgb/`, `depth/`, `depth_smooth/`, and `confidence/`.
- `poses.json` is present with a pose, intrinsics, and timestamp per frame.
- Held-out frames are the ones the manifest lists: every fifth depth frame counting from the first (frames 1, 6, 11, ...). Those are audit only and were never fused.

Get the folder off the phone the way you normally export a walk or calibration capture. There was no Export-tab change in this build; capture folders appear in Documents like the app's other captures.

## What to send back

- The capture folder name, and the frame count from the manifest.
- Anything that looked wrong while capturing: the app saying unavailable, frames skipped, a frozen preview, or a folder missing any of the five parts above.
- A line on the room itself: roughly how far the farthest object was, and whether the floor stayed in view.

## What this does not prove

- It proves the on-device path works and produces the format the pipeline expects. It does not prove the audit yet.
- The pipeline-side work (acceptance checks, scale anchoring, fusion input, held-out audit) is specified but not built, and needs a separate go-ahead after a real capture exists.
- Only the sceneDepth confidence map is saved, not the smoothed map's own confidence. That is a known shortfall of this build, recorded in the build report.

## What happens next

Once a real capture exists and its folder checks out, the three gate numbers from the phased plan can be measured on it: share of audited objects with enough held-out LiDAR coverage to be checked at all, median held-out LiDAR versus measured mesh depth difference within 3 metres, and the LiDAR versus splat depth disagreement rate. Those numbers decide whether the phone sensor is enough or an external scanner comes back for a decision. No scanner purchase happens before that report reaches the maintainer.
