"""A hand-built frame in a cubic box and a synthetic six-frame contact trace."""
import numpy as np

from mof_md_tools.contacts import interface_counts
from mof_md_tools.geometry import PeriodicCell
from mof_md_tools.timeseries import contact_runs


def main():
    cell = PeriodicCell(np.diag([10., 10., 10.]))
    positions = [[0.25, 2, 2], [0.50, 2, 2], [9.75, 2, 2], [5, 7, 5]]
    chains = ["A", "A", "B", "C"]
    residues = [1, 1, 1, 1]
    counts = interface_counts(positions, chains, residues, cell, cutoffs=[1.0])[1.0]
    print("Residue contacts per interface", counts)
    print("Qmin", min(counts.values()), "Qsum", sum(counts.values()))
    for run in contact_runs([False, True, True, False, False, True], frame_spacing=2.0):
        print("Observed contact", run)


if __name__ == "__main__":
    main()
