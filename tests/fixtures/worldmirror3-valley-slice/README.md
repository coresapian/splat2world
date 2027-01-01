# WorldMirror 3 Valley test fixture

A real slice of a WorldMirror 3 output for the Valley example scene
(11 frames at 672x384, 1,126,617 points). The slice keeps:

- The first three cameras from `cameras.npz`, unchanged poses.
- The first three prediction frames cropped to x 288:416, y 128:224
  (128x96), with principal points shifted by the crop offset.
- A deterministic stride sample of 3,000 point cloud vertices across the full cloud, stored as `pointcloud.bin`
  because the repository ignores `*.ply` pipeline data. Tests copy
  the fixture and restore the `pointcloud.ply` name.

Source file SHA-256 values:

```text
7f3da0e454f81d63cfbaa4b94b896b45c0cb5ba5916205458d54d6cc029e930b  pointcloud.ply
6cce635015aef7359d916268eca5cbbb086b6076aac9400883b47c76a8e935de  cameras.npz
f447c01f5ffe996d213d41d3d32e054966bf590205d9621f9344d2115752bcf1  predictions.npz
```
