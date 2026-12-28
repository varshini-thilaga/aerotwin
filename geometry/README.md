# geometry/ (owner: P3)

Parametric cooled turbine-blade section and the shared `mesh.npz` contract.

```bash
pip install -r requirements-geometry.txt
python -m geometry.mesh_gen            # writes data/mesh/blade_v1.npz
python -m geometry.plot_mesh           # writes docs/mesh_v1.png
python -m geometry.export_fixture      # JSON fixture for the frontend (synthetic field)
pytest tests/geometry
```

`mesh.npz` keys: `nodes[nn,2]` (float32, m), `triangles[nt,3]` (int32, CCW), `boundary_edges[ne,2]`,
`boundary_tags[ne]` (index into `tag_names`), `tag_names`, `hole_centers`, `hole_radii`, `schema_version`.
Tags: pressure_side, suction_side, leading_edge, trailing_edge, hole_0..hole_3. Node order is fixed once published.

Mesher: Shewchuk Triangle (`triangle` package), used instead of gmsh because it installs with plain pip.
The plan allows "gmsh or shapely with a triangulator".
