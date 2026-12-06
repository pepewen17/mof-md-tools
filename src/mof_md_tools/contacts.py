"""Distinct residue-pair contacts across chains in one periodic frame."""
from itertools import combinations

import numpy as np


def interface_counts(positions, chains, residues, cell, cutoffs):
    """Count a residue pair once if any selected atom pair is at or below a cutoff.

    Each atom has one chain label and one residue ID. Residue IDs may repeat
    between chains. Terminal groups and hydrogens follow the caller's selection.
    Returns {cutoff: {(chain_a, chain_b): count}}, including empty interfaces.
    """
    xyz = np.asarray(positions, dtype=float)
    chains, residues = np.asarray(chains), np.asarray(residues)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Positions must be a finite (n, 3) array")
    if chains.shape != (len(xyz),) or residues.shape != chains.shape:
        raise ValueError("Supply one chain label and one residue ID per selected atom")
    limits = tuple(float(c) for c in cutoffs)
    if not limits or len(set(limits)) != len(limits) or not all(np.isfinite(c) and c>0 for c in limits):
        raise ValueError("Supply distinct, finite, positive distance cutoffs")
    labels = np.unique(chains).tolist()
    if len(labels) < 2:
        raise ValueError("At least two chains are required")
    groups = {}
    for label in labels:
        keep = chains == label
        ids, inverse = np.unique(residues[keep], return_inverse=True)
        groups[label] = (xyz[keep], inverse, len(ids))
    counts = {cutoff: {} for cutoff in limits}
    for a, b in combinations(labels, 2):
        xa, ra, _ = groups[a]
        xb, rb, n_b = groups[b]
        hits = {cutoff: set() for cutoff in limits}
        for i in range(0, len(xa), 128):
            for j in range(0, len(xb), 128):
                delta = cell.minimum_image(xa[i:i+128, None] - xb[None, j:j+128])
                distances = np.linalg.norm(delta, axis=-1)
                for cutoff in limits:
                    u, v = np.nonzero(distances <= cutoff)
                    hits[cutoff].update((ra[i+u]*n_b + rb[j+v]).tolist())
        for cutoff in limits:
            counts[cutoff][(a, b)] = len(hits[cutoff])
    return counts
