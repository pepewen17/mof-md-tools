"""Analytic regression for the finite-cluster Modified Seminario extractor."""

import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import unittest

from mof_md_tools.modified_seminario import CartesianHessian, INPUT_SCHEMA, project_terms


BOHR_ANGSTROM = 0.529177210903
EH_KCAL_MOL = 627.5094740631


def topology(natom, bonds, target_bonds, target_angles):
    return {
        "schema": INPUT_SCHEMA,
        "atoms": [{"element": "Mg", "amber_type": "M1"}] + [
            {"element": "O", "amber_type": f"O{i}"} for i in range(1, natom)
        ],
        "bonds": bonds,
        "target_bonds": target_bonds,
        "target_angles": target_angles,
    }


def bond_fixture():
    coordinates = np.asarray([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    # HA = (1/2) * 0.2 * (x_O - x_Mg - 4)^2.
    mode = np.asarray([-1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    hessian = CartesianHessian(["Mg", "O"], coordinates, 0.2 * np.outer(mode, mode), [0.0] * 5 + [400.0])
    graph = topology(2, [[0, 1]], [[0, 1]], [])
    [bond], issues = project_terms(hessian, graph)
    assert not issues
    np.testing.assert_allclose(bond["amber_k"], 0.1 * EH_KCAL_MOL / BOHR_ANGSTROM**2, rtol=1e-12)
    np.testing.assert_allclose(bond["equilibrium"], 4 * BOHR_ANGSTROM, rtol=1e-12)
    return hessian, graph


def check_bent_harmonic():
    angle = np.deg2rad(104.5)
    r_a, r_c = 3.7, 4.0
    u_a = np.asarray([1.0, 0.0, 0.0])
    u_c = np.asarray([np.cos(angle), np.sin(angle), 0.0])
    coordinates = np.asarray([np.zeros(3), r_a * u_a, r_c * u_c])
    # Exact Hessian at equilibrium of (1/2) * k * (theta - theta_eq)^2.
    k = 0.12
    grad_a = (np.cos(angle) * u_a - u_c) / (r_a * np.sin(angle))
    grad_c = (np.cos(angle) * u_c - u_a) / (r_c * np.sin(angle))
    dq = np.concatenate([-grad_a - grad_c, grad_a, grad_c])
    hessian = CartesianHessian(["Mg", "O", "O"], coordinates, k * np.outer(dq, dq), [0.0] * 9)
    graph = topology(3, [[0, 1], [0, 2]], [], [[1, 0, 2]])
    [bend], issues = project_terms(hessian, graph)
    assert not issues
    # The rank-one off-diagonal eigenvalues include the cross term
    # grad_a . grad_c = -cos(theta)/(r_a*r_c). Eq. 7 is an approximation.
    leg_a = k * (1 - np.cos(angle) * r_a / r_c)
    leg_c = k * (1 - np.cos(angle) * r_c / r_a)
    expected = EH_KCAL_MOL / (2 * (1 / leg_a + 1 / leg_c))
    np.testing.assert_allclose(bend["amber_k"], expected, rtol=1e-12)
    np.testing.assert_allclose(bend["equilibrium"], 104.5, atol=1e-12, rtol=0)
    assert bend["half_angle_scales"] == [1, 1]


def check_multiple_angles():
    length = 4.0
    coordinates = length * np.asarray([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 2**-0.5, 2**-0.5], [0, 0, 1],
    ])
    curvature = np.zeros((15, 15))
    for endpoint, axis, stiffness in ((1, 1, 0.03), (2, 0, 0.05)):
        displacement = np.zeros(15)
        displacement[axis] = -1
        displacement[3 * endpoint + axis] = 1
        curvature += stiffness * np.outer(displacement, displacement)
    hessian = CartesianHessian(["Mg"] + ["O"] * 4, coordinates, curvature, [0.0] * 15)
    graph = topology(5, [[0, 1], [0, 2], [0, 3], [0, 4]], [], [[1, 0, 2]])
    [bend], issues = project_terms(hessian, graph)
    assert not issues
    # Two additional planes on leg 1 contribute cos² of 1/2 and 0.
    np.testing.assert_allclose(bend["half_angle_scales"], [1.25, 1], rtol=1e-12)
    expected = EH_KCAL_MOL / (2 * (1.25 / (length**2 * 0.03) + 1.0 / (length**2 * 0.05)))
    np.testing.assert_allclose(bend["amber_k"], expected, rtol=1e-12)

    # Proper rotation, translation and reversal of the endpoint ordering.
    rotation = np.asarray([[0.80, -0.60, 0.00], [0.48, 0.64, -0.60], [0.36, 0.48, 0.80]])
    transform = np.kron(np.eye(5), rotation)
    rotated = CartesianHessian(hessian.elements, coordinates @ rotation.T + [11, -4, 2],
                               transform @ curvature @ transform.T, hessian.frequencies_cm)
    graph["target_angles"] = [[2, 0, 1]]
    [other], issues = project_terms(rotated, graph)
    assert not issues
    np.testing.assert_allclose(other["half_angle_scales"], [1, 1.25], rtol=1e-12)
    np.testing.assert_allclose(other["amber_k"], expected, rtol=1e-12)

    collinear = coordinates.copy()
    collinear[4] = -collinear[1]
    replacement = CartesianHessian(hessian.elements, collinear, curvature, hessian.frequencies_cm)
    _, issues = project_terms(replacement, graph)
    assert len(issues) == 1 and "Collinear" in issues[0]


def write_orca_fixture(folder, hessian):
    dimension = len(hessian.curvature)
    lines = ["$orca_hessian_file", "", "$hessian", str(dimension)]
    for start in range(0, dimension, 5):
        stop = min(start + 5, dimension)
        lines.append("   " + "    ".join(map(str, range(start, stop))))
        for index, row in enumerate(hessian.curvature[:, start:stop]):
            lines.append(f"{index:5d} " + " ".join(f"{v:18.10E}".replace("E", "D") for v in row))
    lines.extend(["", "$vibrational_frequencies", str(dimension)])
    lines.extend(f"{i:5d} {f:14.6f}" for i, f in enumerate(hessian.frequencies_cm))
    lines.extend(["", "$atoms", str(len(hessian.elements))])
    for atom, xyz in zip(hessian.elements, hessian.coordinates_bohr):
        lines.append(f"{atom:2s} {24.305 if atom == 'Mg' else 15.999} " + " ".join(f"{x:.9f}" for x in xyz))
    lines.extend(["", "$end", ""])
    (folder / "final.hess").write_text("\n".join(lines), encoding="ascii")
    xyz = [str(len(hessian.elements)), "Optimized fixture in angstroms"]
    for element, coords in zip(hessian.elements, hessian.coordinates_bohr * BOHR_ANGSTROM):
        xyz.append(f"{element} " + " ".join(f"{x:.8f}" for x in coords))
    (folder / "final.xyz").write_text("\n".join(xyz) + "\n", encoding="ascii")


def cli_test(hessian, graph, problem=None, bad_xyz=False):
    with TemporaryDirectory() as name:
        folder = Path(name)
        write_orca_fixture(folder, hessian)
        (folder / "graph.json").write_text(json.dumps(graph), encoding="ascii")
        if bad_xyz:
            xyz_path = folder / "final.xyz"
            xyz = xyz_path.read_text(encoding="ascii").replace("2.11670884", "2.21670884")
            xyz_path.write_text(xyz, encoding="ascii")
        process = subprocess.run(
            [sys.executable, "-B", "-m", "mof_md_tools.modified_seminario", "final.hess", "graph.json",
             "candidate.frcmod", "diagnostics.json", "--xyz", "final.xyz"],
            cwd=folder, capture_output=True, text=True, timeout=20,
        )
        report = json.loads((folder / "diagnostics.json").read_text(encoding="utf-8"))
        assert not report["periodic_force_field_validated"]
        frcmod = folder / "candidate.frcmod"
        if problem is None:
            assert process.returncode == 0, process.stderr
            assert report["status"] == "CLUSTER_CANDIDATES_ONLY" and not report["issues"]
            row = next(line for line in frcmod.read_text(encoding="ascii").splitlines() if line.startswith("M1-O1"))
            np.testing.assert_allclose([float(v) for v in row.split()[1:]],
                                       [0.1 * EH_KCAL_MOL / BOHR_ANGSTROM**2, 4 * BOHR_ANGSTROM], atol=5e-7, rtol=0)
        else:
            assert process.returncode == 2 and report["status"] == "BLOCKED", process.stderr
            assert any(problem in issue for issue in report["issues"])
            assert not frcmod.exists()


class ModifiedSeminarioTests(unittest.TestCase):
    def test_analytic_bond(self):
        bond_fixture()

    def test_analytic_bend(self):
        check_bent_harmonic()

    def test_shared_bond_scaling_and_rigid_transform(self):
        check_multiple_angles()

    def test_cli_generates_frcmod(self):
        cli_test(*bond_fixture())

    def test_cli_rejects_coordinate_mismatch(self):
        cli_test(*bond_fixture(), problem="Hessian/XYZ coordinates differ", bad_xyz=True)

    def test_cli_rejects_imaginary_mode(self):
        original, graph = bond_fixture()
        unstable = copy.deepcopy(original)
        unstable.frequencies_cm[5] = -200.0
        cli_test(unstable, graph, problem="exceeds the imaginary tolerance")

    def test_cli_rejects_nonpositive_stiffness(self):
        original, graph = bond_fixture()
        wrong_sign = CartesianHessian(original.elements, original.coordinates_bohr,
                                      -original.curvature, original.frequencies_cm)
        cli_test(wrong_sign, graph, problem="Nonpositive")


if __name__ == "__main__":
    unittest.main()
