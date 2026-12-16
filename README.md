# carp-blas-physics

Bitwise rigid-body mechanics directly over `carp-blas` (`TreeBlas64` and `PyramidBlas64`) built cleanly atop [`carp-physics-3d`](../carp-physics-3d) with zero intermediate triangle-mesh or convex-hull baking:

- **`blas_inertia.carp` (`BlasMassProps`, `BlasInertia`)**:
  Loop-free 64-bit bitplane `POPCNT` + closed-form `FOLD_BIT` solid-cube accumulation (and `dens_lut256` multi-material weighting) computing exact voxel count, mass, local center of mass (`com`), parallel-axis `3x3` inertia tensor (`I_com`), and analytical `3x3` inverse (`I_inv`) — matching continuous analytical integrals to IEEE-754 double precision.
- **`blas_fracture.carp` (`BlasFracture`)**:
  Re-entrant 64-bit `SWAR` `dilate64` + 6-face bitmask Union-Find island connectivity detector (`count-pyramid-islands`) and lossless `FOLD_BIT`-preserving splitter (`split-pyramid-islands!`) that keeps the primary body in place, materializes severed fragments into new `PyramidBlas64` instances without unfolding uniform bricks, recycles emptied parent bricks back to `RingPool`, and computes exact 5-tier `WorldPos128` fragment CoMs (`fragment-world-com`).
- **`blas_narrowphase.carp` (`BlasContact`, `BlasNarrowphase`)**:
  Surface-strided dual-`PyramidBlas64` oriented voxel-vs-voxel narrowphase contact generator (`collide-pyramids`, `collide-pyramids-contacts`, `to-physics-contacts`, `collide-tlas-instances`) that skips buried `FOLD_BIT` interior bricks in `O(1)` and emits native `carp-physics-3d` `Contact` manifolds.
- **`blas_dynamics.carp` & `blas_joints.carp` (`BlasDynamics`, `BlasJoints`, `BlasAVBD`)**:
  Zero-duplication adapter bridging `BlasRigidBody` and `BlasJoint` (`Weld`, `Ball`, `Hinge + Motor`, `Slider + Motor`, breakable force/torque limits) directly onto `carp-physics-3d`'s 3×3 Lie–Poisson `Integrator`, `Solver`, `PhysicsJoints`, and `10,000:1` mass-ratio `AVBD` solver (`BlasAVBD.step-joints!`).

## Verification

```bash
CARP_DIR=/home/sqrew/Desktop/Carp-fork carp -x --log-memory test/blas_physics_test.carp
```
