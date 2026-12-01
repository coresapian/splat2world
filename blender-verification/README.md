# Blender verification fixtures

Small real meshes used to verify the Phase 6 PLY to GLB conversion
and its counts parity rule (see VALIDATION.md, check 12 parity
discussion):

- `Lucy100k.glb` and `Lucy100k-blender.png`: the Lucy100k mesh,
  converted and rendered in Blender; VALIDATION.md records that its
  converted counts were exact and that it was also read back
  independently through Assimp.
- `Wuson.glb` and `Wuson-blender.png`: the Wuson mesh, converted and
  rendered in Blender; converted counts exact per VALIDATION.md.
- `cube.glb` and `cube-blender.png`: a cube, the trivially checkable
  end of the same verification.

Lucy100k and Wuson are real published meshes, not generated test
data. They are kept in the repository because the conversion parity
evidence in VALIDATION.md refers to them; the `.glb` files are
covered by the repository's `*.glb` ignore rule for new files, and
these three are tracked deliberately as fixtures.
