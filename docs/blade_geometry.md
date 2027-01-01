# Blade geometry (P3)

Two blade sections are available. Both are 2D cross-sections with circular cooling holes, written to the same
`mesh.npz` format described in `mesh_contract.md`.

| | `blade_v1.npz` | `blade_v2.npz` |
| --- | --- | --- |
| Purpose | first, thin test section | realistic cooled turbine section, used by the viewer and demo |
| Generate | `python -m geometry.mesh_gen` | `python -m geometry.mesh_gen --preset turbine` |
| Chord | 50 mm | 50 mm |
| Thickness | 15% of chord | 26% of chord |
| Camber | 2% | 10% (roughly 45 degrees of turning) |
| Trailing edge | sharp, about 0.3 mm | blunt, 1.1 mm |
| Cooling holes | 4, radii 1.0 to 2.4 mm | 5, radii 1.9 to 3.9 mm |
| Nodes, triangles | 509, 765 | 562, 831 |
| Smallest edge | 0.04 mm | 0.30 mm |

Do not change `blade_v1.npz`, because other team members may already use it. The mesh quality reports are in
`mesh_quality_v1.md` and `mesh_quality_v2.md`.

## How the v2 shape is built

1. A NACA 4-digit thickness distribution is wrapped around a strongly cambered centre line. A larger thickness and
   camber give the thick body, rounded nose and curved suction side of a turbine blade.
2. A linear term adds extra thickness toward the trailing edge, so it ends in a 1.1 mm blunt edge like a real blade.
3. Outline points are dense at the nose and coarser toward the trailing edge, which avoids needlessly tiny elements.
4. Cooling holes sit on the centre line. Their radii follow the local blade thickness and are reduced until every
   wall is at least 1 mm thick and no two holes get closer than 1 mm.
5. Boundary tags: pressure_side, suction_side, leading_edge, trailing_edge and hole_0 to hole_4.

All parameters live in `BladeParams` and `turbine_params()` in `geometry/blade_profile.py`.

## Limits

This is a generic illustrative section. It is not the geometry of a specific engine blade, and the cooling holes are
simple circles rather than real passage shapes.
