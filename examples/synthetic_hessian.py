"""Project the analytic Hessian of a one-dimensional spring between two toy atoms."""
import numpy as np

from mof_md_tools.modified_seminario import CartesianHessian, INPUT_SCHEMA, project_terms


def main():
    direction = np.array([-1., 0., 0., 1., 0., 0.])
    hessian = CartesianHessian(
        elements=["Mg", "O"],
        coordinates_bohr=np.array([[0., 0., 0.], [4., 0., 0.]]),
        curvature=0.2*np.outer(direction, direction),
        frequencies_cm=[0.]*5 + [400.],
    )
    graph = {"schema": INPUT_SCHEMA,
             "atoms": [{"element": "Mg", "amber_type": "M1"}, {"element": "O", "amber_type": "O1"}],
             "bonds": [[0, 1]], "target_bonds": [[0, 1]], "target_angles": []}
    terms, issues = project_terms(hessian, graph)
    if issues:
        raise ValueError(issues)
    bond = terms[0]
    print("Toy spring, AMBER K", bond["amber_k"], bond["amber_k_units"])


if __name__ == "__main__":
    main()
