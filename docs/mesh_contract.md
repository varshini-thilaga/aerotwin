# Blade mesh contract (P3)

This document describes `data/mesh/blade_v1.npz`, the shared mesh used by the
solver, the models and the viewer. Written by P3 (geometry and visualization).

## How to generate and load

```bash
python -m geometry.mesh_gen          # writes data/mesh/blade_v1.npz
python -m geometry.plot_mesh         # writes docs/mesh_v1.png
```

```python
from geometry.mesh_gen import load_mesh
mesh = load_mesh("data/mesh/blade_v1.npz")
```

## Arrays in the file

| Key | Shape | Type | Meaning |
| --- | --- | --- | --- |
| nodes | [509, 2] | float32 | x, y position of each mesh point, in metres |
| triangles | [765, 3] | int32 | node indices of each triangle, counter-clockwise |
| boundary_edges | [259, 2] | int32 | node indices at the ends of each boundary edge |
| boundary_tags | [259] | int32 | index into tag_names for each boundary edge |
| tag_names | [9] | str | interior, pressure_side, suction_side, leading_edge, trailing_edge, hole_0 to hole_3 |
| hole_centers | [4, 2] | float32 | centre of each cooling hole, in metres |
| hole_radii | [4] | float32 | radius of each cooling hole, in metres |
| schema_version | single | str | "1.0" |

## Geometry

- Chord length is 50 mm (x from 0 to 0.05 m).
- Section is a NACA 4-digit airfoil with a blunt trailing edge.
- Four circular cooling holes sit on the camber line, radii 2.4, 2.4, 1.7 and 1.0 mm.
- All values use SI units (metres, seconds, Kelvin).

## Rules for everyone using this mesh

1. Never reorder the nodes. A temperature array `T[i]` always belongs to `nodes[i]`.
2. If the geometry or mesh settings change, publish a new file (`blade_v2.npz`)
   and tell the team. Do not overwrite `blade_v1.npz`.
3. The viewer shows this as a 2D section field, extruded for visualization.
   The model is not a full 3D simulation.

## Boundary tags

Boundary conditions are applied by tag. The `pressure_side` and `suction_side` are the
outer gas-path surfaces, `leading_edge` and `trailing_edge` close the profile, and
`hole_0` to `hole_3` are the internal cooling-channel walls.
