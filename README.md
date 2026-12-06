# MOF MD tools

Python methods for measuring contacts and ring geometry in periodic trajectories, estimating sampling uncertainty, and projecting local Mg–O force constants from a finite-cluster Hessian. The examples construct their coordinates and harmonic springs from scratch.

## Install and run

From the root of the checkout in a Python 3.10+ environment, run

```sh
python -m pip install .
python examples/synthetic_contacts.py
python examples/synthetic_hessian.py
python -m unittest discover -s tests -v
```

NumPy is the only runtime dependency. The synthetic examples and tests run on a CPU.

## Measure a trajectory frame

`PeriodicCell` takes the three cell vectors as rows. It supports orthorhombic cells and hexagonal cells with equal basal axes at 60° or 120° and a perpendicular third axis. For a trajectory with a changing box, construct the cell from each frame. Coordinates, cell vectors and cutoffs must share a length unit.

```python
from mof_md_tools.contacts import interface_counts
from mof_md_tools.geometry import PeriodicCell, ring_geometry

cell = PeriodicCell(box_vectors)
counts = interface_counts(heavy_atom_xyz, chain_ids, residue_ids, cell, cutoffs=[4.5])
interfaces = counts[4.5]
q_min = min(interfaces.values())
q_sum = sum(interfaces.values())
ring = ring_geometry(guest_ring_xyz, wall_ring_xyz, cell)
```

Each interchain residue pair counts once at a given cutoff, even if several atom pairs touch. Every pair of selected chains appears in the output, including interfaces with zero contacts. The caller supplies the selected atoms and decides whether terminal caps count as residues. Residue IDs must distinguish residues within each chain.

Ring coordinates should describe compact groups whose atoms can be imaged relative to their first atom. The function fits each ring plane independently and returns the centroid separation, unsigned angle between plane normals (0–90°), height above the **second** ring plane and lateral displacement in that plane.

## Interpret a time series

`contact_runs(flags, frame_spacing)` returns consecutive occupied intervals, their zero-based first and last frames, and whether each interval meets an observation boundary. Apparent duration is the number of occupied frames times the saved-frame spacing. A one-frame observation therefore has one interval of apparent duration. Exchange between saved frames remains unresolved.

`sampling_diagnostic(values, frame_spacing)` estimates lag-one autocorrelation, statistical inefficiency, integrated time and effective sample size for one uniformly sampled series. It uses FFT autocovariance and the initial positive, monotone sequence of paired autocorrelations. Constant series return undefined correlation and sample-size estimates. Independent preparations remain the units for comparisons across trajectories. Both functions live in `mof_md_tools.timeseries`.

## Project bonded terms from an ORCA Hessian

```sh
mof-seminario cluster.hess graph.json candidate.frcmod diagnostics.json --xyz optimized.xyz
```

Supply a native ORCA Cartesian Hessian, a matching optimized XYZ in ångströms, and a JSON graph with zero-based atom indices. List every atom and bond in the finite cluster. Select only the Mg–O bonds and adjacent angles for which parameters are required. Every atom appearing in a target term needs an AMBER atom type. This is the graph for the two-atom synthetic spring in the example.

```json
{
  "schema": "mof_md_tools_modified_seminario_inputs/1",
  "atoms": [{"element": "Mg", "amber_type": "M1"}, {"element": "O", "amber_type": "O1"}],
  "bonds": [[0, 1]],
  "target_bonds": [[0, 1]],
  "target_angles": []
}
```

The extractor checks Hessian symmetry, atom ordering, optimized coordinates, low frequencies and conflicting atom-type assignments. The JSON diagnostics retain per-term projections and units. The output uses the AMBER harmonic convention `E = K(q − q₀)²`, with bond constants in kcal mol⁻¹ Å⁻² and angle constants in kcal mol⁻¹ rad⁻². Use the resulting fragment parameters as candidates for a separate force-field benchmark.

The bond and angle projections follow Allen, Payne and Cole, *Harmonic Force Constants for Molecular Mechanics Force Fields via Hessian Matrix Projection*, J. Chem. Theory Comput. **14** (2018), 274–281. [Method paper](https://doi.org/10.1021/acs.jctc.7b00785)

## License

This software is available under the [MIT License](LICENSE).
