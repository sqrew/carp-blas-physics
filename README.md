# carp-blas-physics

Bitwise rigid-body mechanics directly over `carp-blas` (`TreeBlas64` and `PyramidBlas64`) with zero intermediate triangle-mesh or convex-hull baking:

- **`blas_inertia.carp` (`BlasMassProps`, `BlasInertia`)**:
  Loop-free 64-bit bitplane `POPCNT` + closed-form `FOLD_BIT` solid-cube accumulation computing exact voxel count, mass, local center of mass, parallel-axis `3x3` inertia tensor (`I_com`), and analytical `3x3` inverse (`I_inv`) — matching continuous analytical integrals to IEEE-754 double precision. Implements `zero` for drop-in `carp-ecs-lite` `ECS.defworld` usage.
- **`blas_fracture.carp` (`BlasFracture`)**:
  Re-entrant 64-bit `SWAR` `dilate64` + 6-face bitmask Union-Find island connectivity detector (`count-pyramid-islands`) and lossless `FOLD_BIT`-preserving splitter (`split-pyramid-islands!`) that keeps the primary body in place, materializes severed fragments into new `PyramidBlas64` instances without unfolding uniform bricks, recycles emptied parent bricks back to `RingPool`, and computes exact 5-tier `WorldPos128` fragment CoMs (`fragment-world-com`).
- **`blas_narrowphase.carp` (`BlasContact`, `BlasNarrowphase`)**:
  Surface-strided dual-`PyramidBlas64` oriented voxel-vs-voxel narrowphase contact generator (`collide-pyramids`, `collide-tlas-instances`) that skips buried `FOLD_BIT` interior bricks in `O(1)` and extracts outward surface normals from 6-neighbor occupancy gradients.

## Verification

```bash
CARP_DIR=/home/sqrew/Desktop/Carp-fork carp -x --log-memory test/blas_physics_test.carp
```
