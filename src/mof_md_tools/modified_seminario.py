"""Extract finite-cluster Mg–O candidates from an ORCA Cartesian Hessian.

Atom indices in the topology JSON are zero-based. The bonds array supplies the
complete connected cluster graph, including bonds outside the fitted terms.
Only atoms in target terms require amber_type. The XYZ must be the optimized
geometry in angstroms.

Uses Allen, Payne & Cole (2018), DOI 10.1021/acs.jctc.7b00785, eqs. 4 and 12.
The authors' Python implementation also averages bond endpoint orderings.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys

import numpy as np


BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_TO_KCAL_MOL = 627.5094740631
XYZ_TOLERANCE_ANGSTROM = 2e-5
IMAGINARY_TOLERANCE_CM = 20.0
MIN_PLANE_SINE = 1e-6
INPUT_SCHEMA = "mof_md_tools_modified_seminario_inputs/1"
OUTPUT_SCHEMA = "mof_md_tools_modified_seminario_diagnostics/1"


@dataclass
class CartesianHessian:
    elements: list[str]
    coordinates_bohr: np.ndarray
    curvature: np.ndarray
    frequencies_cm: list[float]


def tokens_by_section(path: Path) -> dict[str, list[list[str]]]:
    sections = {}
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.split("#", 1)[0].strip()
        if text.startswith("$"):
            current = text.lower()
            if current in sections:
                raise ValueError(f"Repeated Hessian section {current}")
            sections[current] = []
        elif text and current is not None:
            sections[current].append(text.split())
    return sections


def require_section(sections: dict, name: str) -> list[list[str]]:
    if not sections.get(name):
        raise ValueError(f"Missing or empty Hessian section {name}")
    return sections[name]


def finite_float(text: str) -> float:
    value = float(text.replace("D", "E").replace("d", "e"))
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite value {text!r}")
    return value


def read_orca_hessian(path: Path) -> CartesianHessian:
    sections = tokens_by_section(path)
    if "$orca_hessian_file" not in sections:
        raise ValueError("Missing native ORCA Hessian header")
    atoms = require_section(sections, "$atoms")
    natom = len(atoms) - 1
    if natom < 2 or atoms[0] != [str(natom)]:
        raise ValueError("Invalid atom count in $atoms")
    elements = []
    positions = []
    for index, record in enumerate(atoms[1:]):
        if len(record) != 5 or finite_float(record[1]) <= 0:
            raise ValueError(f"Invalid ORCA atom row {index}")
        elements.append(record[0].capitalize())
        positions.append([finite_float(x) for x in record[2:]])

    rows = require_section(sections, "$hessian")
    dimension = 3 * natom
    if rows[0] != [str(dimension)]:
        raise ValueError("Hessian dimension must equal three times the atom count")
    matrix = np.empty((dimension, dimension))
    row_offset = 1
    col_offset = 0
    while row_offset < len(rows):
        columns = rows[row_offset]
        stop = col_offset + len(columns)
        if stop > dimension or list(map(int, columns)) != list(range(col_offset, stop)):
            raise ValueError(f"Invalid Hessian column block at column {col_offset}")
        block = rows[row_offset + 1 : row_offset + 1 + dimension]
        if len(block) != dimension:
            raise ValueError(f"Incomplete Hessian column block starting at {col_offset}")
        for index, record in enumerate(block):
            if len(record) != 1 + len(columns) or int(record[0]) != index:
                raise ValueError(f"Invalid Hessian row {index} in column block {col_offset}")
            matrix[index, col_offset:stop] = [finite_float(x) for x in record[1:]]
        row_offset += dimension + 1
        col_offset = stop
    if col_offset != dimension:
        raise ValueError("Hessian matrix is incomplete")
    if not np.allclose(matrix, matrix.T, rtol=1e-6, atol=1e-7):
        raise ValueError("The Cartesian Hessian is not symmetric at text grid precision")

    rows = require_section(sections, "$vibrational_frequencies")
    if rows[0] != [str(dimension)] or len(rows) != dimension + 1:
        raise ValueError("Unexpected native vibrational frequency count")
    frequencies = []
    for index, record in enumerate(rows[1:]):
        if len(record) != 2 or int(record[0]) != index:
            raise ValueError(f"Invalid vibrational frequency row {index}")
        frequencies.append(finite_float(record[1]))
    return CartesianHessian(elements, np.asarray(positions), (matrix + matrix.T) / 2, frequencies)


def compare_xyz(path: Path, hessian: CartesianHessian) -> float:
    records = path.read_text(encoding="utf-8").splitlines()
    natom = len(hessian.elements)
    if not records or records[0].strip() != str(natom):
        raise ValueError("Optimized XYZ atom count differs from the Hessian")
    rows = [line.split() for line in records[2:] if line.strip()]
    if len(rows) != natom or any(len(record) != 4 for record in rows):
        raise ValueError("Expected one optimized four-column XYZ frame")
    if [row[0].capitalize() for row in rows] != hessian.elements:
        raise ValueError("Optimized XYZ element order differs from the Hessian")
    positions = np.asarray([[finite_float(x) for x in row[1:]] for row in rows])
    maximum_difference = float(np.max(np.abs(positions - hessian.coordinates_bohr * BOHR_TO_ANGSTROM)))
    if maximum_difference > XYZ_TOLERANCE_ANGSTROM:
        raise ValueError(f"Hessian/XYZ coordinates differ by {maximum_difference:.6g} angstrom")
    return maximum_difference


def read_indices(data: dict, key: str, size: int, natom: int) -> list[tuple[int, ...]]:
    rows = data.get(key)
    if not isinstance(rows, list):
        raise ValueError(f"{key} must be an array of index tuples")
    terms = []
    seen = set()
    for row in rows:
        if not isinstance(row, list) or len(row) != size:
            raise ValueError(f"Expected {size} atom indices in {key}, got {row!r}")
        if any(type(i) is not int or not 0 <= i < natom for i in row) or len(set(row)) != size:
            raise ValueError(f"Invalid atom indices in {key}, got {row!r}")
        term = tuple(row)
        canonical = min(term, term[::-1])
        if canonical in seen:
            raise ValueError(f"Duplicate indexed term in {key}: {row!r}")
        terms.append(term)
        seen.add(canonical)
    return terms


def validate_topology(data: dict, hessian: CartesianHessian) -> tuple:
    if not isinstance(data, dict) or data.get("schema") != INPUT_SCHEMA:
        raise ValueError(f"Expected topology schema {INPUT_SCHEMA}")
    atoms = data.get("atoms")
    natom = len(hessian.elements)
    if not isinstance(atoms, list) or len(atoms) != natom:
        raise ValueError("Topology and Hessian atom counts differ")
    atom_types = []
    for index, (record, element) in enumerate(zip(atoms, hessian.elements)):
        if not isinstance(record, dict) or record.get("element") != element:
            raise ValueError(f"Topology element at atom {index} differs from Hessian element {element}")
        atom_type = record.get("amber_type")
        if atom_type is not None and (not isinstance(atom_type, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9+]?", atom_type)):
            raise ValueError(f"Invalid AMBER atom type {atom_type!r} at atom {index}")
        atom_types.append(atom_type)

    graph = [set() for _ in atoms]
    mg_o_edges = set()
    for a, b in read_indices(data, "bonds", 2, natom):
        graph[a].add(b)
        graph[b].add(a)
        elements = {hessian.elements[a], hessian.elements[b]}
        length = np.linalg.norm(hessian.coordinates_bohr[b] - hessian.coordinates_bohr[a])
        length *= BOHR_TO_ANGSTROM
        if length < 0.5 or length > (1.6 if "H" in elements else 3.0):
            raise ValueError(f"Bond ({a}, {b}) has an implausible length of {length:.5g} angstrom")
        if elements == {"Mg", "O"}:
            mg_o_edges.add(frozenset((a, b)))
    connected = {0}
    stack = [0]
    while stack:
        adjacent = graph[stack.pop()] - connected
        connected.update(adjacent)
        stack.extend(adjacent)
    if len(connected) != natom:
        raise ValueError("Cluster graph must include every atom in a single connected component")

    target_bonds = read_indices(data, "target_bonds", 2, natom)
    target_angles = read_indices(data, "target_angles", 3, natom)
    if not target_bonds and not target_angles:
        raise ValueError("At least one target bond or angle is required")
    for a, b in target_bonds:
        if frozenset((a, b)) not in mg_o_edges:
            raise ValueError(f"Target bond ({a}, {b}) is not a declared Mg–O edge")
    for a, b, c in target_angles:
        if a not in graph[b] or c not in graph[b]:
            raise ValueError(f"Both legs of angle ({a}, {b}, {c}) must be declared graph edges")
        if frozenset((a, b)) not in mg_o_edges and frozenset((b, c)) not in mg_o_edges:
            raise ValueError(f"Angle ({a}, {b}, {c}) lacks a Mg–O leg")
    for term in target_bonds + target_angles:
        if any(atom_types[i] is None for i in term):
            raise ValueError(f"An atom in target {term} has no AMBER type")
    return graph, atom_types, target_bonds, target_angles


def bond_direction(coordinates: np.ndarray, center: int, endpoint: int) -> tuple:
    displacement = coordinates[endpoint] - coordinates[center]
    length = float(np.linalg.norm(displacement))
    return displacement / length, length


def spectral_projection(curvature: np.ndarray, a: int, b: int, unit: np.ndarray) -> float:
    # An off-diagonal block need not be symmetric even when the full Hessian is.
    force_block = -curvature[3 * a : 3 * a + 3, 3 * b : 3 * b + 3]
    eigenvalues, eigenvectors = np.linalg.eig(force_block)
    if np.linalg.cond(eigenvectors) > 1e8:
        raise ValueError(f"Ill-conditioned interatomic eigenvectors for pair ({a}, {b})")
    projected = np.dot(eigenvalues, np.abs(eigenvectors.conj().T @ unit))
    if abs(projected.imag) > 1e-8 * float(np.linalg.norm(force_block)):
        raise ValueError(f"Spectral projection for pair ({a}, {b}) is not real")
    value = float(projected.real)
    if not math.isfinite(value) or value <= 1e-10 * float(np.linalg.norm(force_block)):
        raise ValueError(f"Nonpositive or numerically unresolved stiffness for pair ({a}, {b})")
    return value


def in_plane_direction(axis: np.ndarray, other: np.ndarray) -> np.ndarray:
    perpendicular = other - np.dot(axis, other) * axis
    norm = np.linalg.norm(perpendicular)
    if norm < MIN_PLANE_SINE:
        raise ValueError("Collinear bonds leave an incident angle plane undefined")
    return perpendicular / norm


def half_angle_scale(graph: list[set[int]], coordinates: np.ndarray, center: int,
                     endpoint: int, opposite: int, axis: np.ndarray, plane: np.ndarray) -> float:
    others = sorted(graph[center] - {endpoint, opposite})
    contributions = []
    for other in others:
        adjacent_axis, _ = bond_direction(coordinates, center, other)
        adjacent_plane = in_plane_direction(axis, adjacent_axis)
        contributions.append(float(np.dot(plane, adjacent_plane)) ** 2)
    return 1.0 + sum(contributions) / len(contributions) if contributions else 1.0


def bond_candidate(hessian: CartesianHessian, a: int, b: int) -> dict:
    axis, length = bond_direction(hessian.coordinates_bohr, a, b)
    ab = spectral_projection(hessian.curvature, a, b, axis)
    ba = spectral_projection(hessian.curvature, b, a, -axis)
    curvature = (ab + ba) / 2
    return {
        "amber_k": 0.5 * curvature * HARTREE_TO_KCAL_MOL / BOHR_TO_ANGSTROM**2,
        "amber_k_units": "kcal/mol/angstrom^2",
        "equilibrium": length * BOHR_TO_ANGSTROM,
        "equilibrium_units": "angstrom",
        "projection_hartree_per_bohr_squared": [ab, ba],
    }


def angle_candidate(hessian: CartesianHessian, graph: list[set[int]], a: int, b: int, c: int) -> dict:
    coordinates = hessian.coordinates_bohr
    ab, ab_length = bond_direction(coordinates, b, a)
    cb, cb_length = bond_direction(coordinates, b, c)
    plane_a = in_plane_direction(ab, cb)
    plane_c = in_plane_direction(cb, ab)
    scale_a = half_angle_scale(graph, coordinates, b, a, c, ab, plane_a)
    scale_c = half_angle_scale(graph, coordinates, b, c, a, cb, plane_c)
    projected_a = spectral_projection(hessian.curvature, a, b, plane_a)
    projected_c = spectral_projection(hessian.curvature, c, b, plane_c)
    compliance = scale_a / (ab_length**2 * projected_a) + scale_c / (cb_length**2 * projected_c)
    angle = math.atan2(float(np.linalg.norm(np.cross(ab, cb))), float(np.dot(ab, cb)))
    return {
        "amber_k": 0.5 * HARTREE_TO_KCAL_MOL / compliance,
        "amber_k_units": "kcal/mol/radian^2",
        "equilibrium": math.degrees(angle),
        "equilibrium_units": "degree",
        "projection_hartree_per_bohr_squared": [projected_a, projected_c],
        "half_angle_scales": [scale_a, scale_c],
    }


def project_terms(hessian: CartesianHessian, topology: dict) -> tuple[list[dict], list[str]]:
    graph, types, target_bonds, target_angles = validate_topology(topology, hessian)
    candidates = []
    issues = []
    for kind, terms in (("bond", target_bonds), ("angle", target_angles)):
        for term in terms:
            record = {"kind": kind, "atom_indices": list(term), "amber_types": [types[i] for i in term]}
            try:
                if kind == "bond":
                    record.update(bond_candidate(hessian, *term))
                else:
                    record.update(angle_candidate(hessian, graph, *term))
                if not math.isfinite(record["amber_k"]) or round(record["amber_k"], 6) <= 0:
                    raise ValueError("Force constant cannot be represented as a finite positive AMBER value")
            except (ValueError, np.linalg.LinAlgError) as error:
                record["issue"] = str(error)
                issues.append(f"{kind} {term}: {error}")
            candidates.append(record)
    return candidates, issues


def format_frcmod(candidates: list[dict]) -> tuple[str, list[str]]:
    sections = {"bond": {}, "angle": {}}
    collisions = []
    for record in candidates:
        if "issue" in record:
            continue
        types = tuple(record["amber_types"])
        key = min(types, types[::-1])
        parameters = f"{record['amber_k']:12.6f} {record['equilibrium']:12.6f}"
        prior = sections[record["kind"]].setdefault(key, parameters)
        if prior != parameters:
            collisions.append(f"Conflicting values for {'-'.join(key)} at atoms {record['atom_indices']}")
    lines = ["Modified Seminario finite-cluster Mg-O bonded candidates", "", "MASS", ""]
    for kind, header in (("bond", "BOND"), ("angle", "ANGL")):
        lines.append(header)
        for key, values in sorted(sections[kind].items()):
            lines.append("-".join(f"{atom_type:<2}" for atom_type in key) + " " + values)
        lines.append("")
    lines.extend(["DIHE", "", "IMPR", "", "NONB", ""])
    return "\n".join(lines) + "\n", collisions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hessian", type=Path, help="final ORCA .hess from a full frequency calculation")
    parser.add_argument("topology", type=Path, help="full finite cluster graph and fit targets in JSON")
    parser.add_argument("frcmod", type=Path, help="output candidate bonded AMBER parameters")
    parser.add_argument("diagnostics", type=Path, help="output per-term projections and validation in JSON")
    parser.add_argument("--xyz", type=Path, required=True, help="matching optimized ORCA .xyz in angstroms")
    parser.add_argument("--imaginary-tolerance-cm", type=float, default=IMAGINARY_TOLERANCE_CM,
                        help="block candidates for a signed native frequency below this negative magnitude")
    args = parser.parse_args()
    tolerance = args.imaginary_tolerance_cm
    if not math.isfinite(tolerance) or tolerance < 0:
        parser.error("--imaginary-tolerance-cm must be finite and nonnegative")
    files = [args.hessian, args.topology, args.xyz, args.frcmod, args.diagnostics]
    if len(set(path.resolve() for path in files)) != len(files):
        parser.error("All inputs and outputs must have distinct paths")
    if args.frcmod.exists() or args.diagnostics.exists():
        parser.error("Use unused paths for the two outputs")

    diagnostics = {
        "schema": OUTPUT_SCHEMA,
        "hessian": args.hessian.name,
        "topology": args.topology.name,
        "xyz": args.xyz.name,
        "curvature_units": "hartree/bohr^2",
        "hessian_coordinate_units": "bohr",
        "xyz_coordinate_units": "angstrom",
        "amber_energy_convention": "E=K*(q-q0)^2",
        "imaginary_tolerance_cm_minus_1": tolerance,
        "periodic_force_field_validated": False,
        "candidates": [],
        "issues": [],
    }
    try:
        hessian = read_orca_hessian(args.hessian)
        diagnostics["xyz_maximum_coordinate_difference_angstrom"] = compare_xyz(args.xyz, hessian)
        diagnostics["negative_frequencies_cm_minus_1"] = [f for f in hessian.frequencies_cm if f < 0]
        if min(hessian.frequencies_cm) < -tolerance:
            raise ValueError(f"Native frequency {min(hessian.frequencies_cm):.3f} cm^-1 exceeds the imaginary tolerance")
        topology = json.loads(args.topology.read_text(encoding="utf-8"))
        diagnostics["candidates"], diagnostics["issues"] = project_terms(hessian, topology)
        frcmod_text, collisions = format_frcmod(diagnostics["candidates"])
        diagnostics["issues"].extend(collisions)
        if not diagnostics["issues"]:
            with args.frcmod.open("x", encoding="ascii", newline="\n") as destination:
                destination.write(frcmod_text)
    except (OSError, ValueError, np.linalg.LinAlgError) as error:
        diagnostics["issues"].append(str(error))

    diagnostics["status"] = "BLOCKED" if diagnostics["issues"] else "CLUSTER_CANDIDATES_ONLY"
    with args.diagnostics.open("x", encoding="utf-8", newline="\n") as destination:
        json.dump(diagnostics, destination, indent=2, allow_nan=False)
        destination.write("\n")
    if diagnostics["issues"]:
        print("\n".join(diagnostics["issues"]), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
