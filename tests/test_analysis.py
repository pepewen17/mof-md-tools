import unittest
from itertools import product

import numpy as np

from mof_md_tools.contacts import interface_counts
from mof_md_tools.geometry import PeriodicCell, ring_geometry
from mof_md_tools.timeseries import contact_runs, sampling_diagnostic


class PeriodicGeometryTests(unittest.TestCase):
    def test_skew_minimum_image_and_reimaging(self):
        for sign in (-1, 1):
            box = np.array([[10, 0, 0], [sign*5, 5*3**0.5, 0], [0, 0, 14.]])
            cell = PeriodicCell(box)
            delta = np.array([[.49, sign*.47, .1], [-.25, .35, -.23]]) @ box
            shifts = np.array(list(product(range(-2, 3), repeat=3))) @ box
            brute = np.linalg.norm(delta[:,None]+shifts[None,:], axis=-1).min(axis=1)
            np.testing.assert_allclose(np.linalg.norm(cell.minimum_image(delta), axis=1), brute)
            np.testing.assert_allclose(cell.minimum_image(delta+box[1]-3*box[2]), cell.minimum_image(delta))

    def test_ring_crosses_a_periodic_face(self):
        box = np.diag([20., 20., 20.])
        cell = PeriodicCell(box)
        first = np.array([[19,9,8],[1,9,8],[1,11,8],[19,11,8]])
        second = (first+[2,0,3]) % 20
        metrics = ring_geometry(first,second,cell)
        np.testing.assert_allclose([metrics.centroid_distance,metrics.normal_angle_deg,
                                    metrics.height_above_second_plane,metrics.lateral_slip],
                                   [13**0.5,0,3,2], atol=1e-12)

    def test_invalid_ring_and_cell(self):
        cell = PeriodicCell(np.eye(3)*10)
        with self.assertRaises(ValueError):
            ring_geometry([[0,0,0],[1,0,0],[2,0,0]],np.eye(3),cell)
        with self.assertRaises(ValueError):
            PeriodicCell([[10,0,0],[4,7,0],[1,0,12]])

    def test_rotating_the_cell_and_coordinates_together(self):
        box = np.array([[10.,0,0],[-5,5*3**0.5,0],[0,0,14.]])
        rotation = np.array([[0.8,-0.6,0.],[0.6,0.8,0.],[0.,0.,1.]])
        delta = np.array([[.45,-.47,.22]]) @ box
        original = PeriodicCell(box).minimum_image(delta)
        rotated = PeriodicCell(box @ rotation).minimum_image(delta @ rotation)
        np.testing.assert_allclose(rotated, original @ rotation)


class ContactTests(unittest.TestCase):
    def test_distinct_residues_and_empty_interfaces(self):
        cell = PeriodicCell(np.eye(3)*8)
        positions = [[0,0,0],[0,0,.25],[7.5,0,0],[7,0,0],[4,4,4]]
        counts = interface_counts(positions, list("AABBC"), [8,8,8,9,8], cell, [.5,1.0])
        self.assertEqual(counts[.5], {("A","B"):1,("A","C"):0,("B","C"):0})
        self.assertEqual(counts[1.0][("A","B")],2)

    def test_runs_at_observation_boundaries(self):
        runs = contact_runs([1,1,0,0,1],2)
        self.assertEqual([(r.first_frame,r.last_frame,r.apparent_duration,
                           r.left_censored,r.right_censored) for r in runs],
                         [(0,1,4.,True,False),(4,4,2.,False,True)])
        self.assertEqual(contact_runs([0,0],2),[])
        with self.assertRaises(ValueError):
            contact_runs([0,2],1)

    def test_a_residue_pair_spanning_atom_blocks_counts_once(self):
        positions = [[1.,1.,1.]]*129 + [[1.,1.,2.]]*129
        counts = interface_counts(positions, ["A"]*129+["B"]*129, [5]*258,
                                  PeriodicCell(np.eye(3)*8), [1.0])
        self.assertEqual(counts[1.0][("A","B")], 1)

    def test_sampling_against_direct_covariance(self):
        x = np.array([3,3,2,2,1,1,0,0.])
        z = x-x.mean()
        rho = np.array([np.dot(z[:len(x)-i],z[i:])/np.dot(z,z) for i in range(len(x))])
        pairs = rho[::2]+rho[1::2]
        stop = next((i for i,p in enumerate(pairs) if p<=0),len(pairs))
        expected_g = max(1.,2*sum(min(pairs[:j+1]) for j in range(stop))-1)
        result = sampling_diagnostic(x,2)
        self.assertAlmostEqual(result.lag_one_correlation,rho[1])
        self.assertAlmostEqual(result.integrated_time,expected_g)
        self.assertAlmostEqual(result.effective_sample_size,len(x)/expected_g)
        self.assertIsNone(sampling_diagnostic([3,3]).effective_sample_size)


if __name__ == "__main__":
    unittest.main()
