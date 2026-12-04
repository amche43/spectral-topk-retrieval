import unittest
from unittest.mock import patch

import numpy as np

from graph_numerics import Chebyshev, Krylov
from graph_retrieval_adaptive_audit import (boundary, polynomial_page, row_norms,
                                            spectral_floor)
from scipy import sparse
from scipy.linalg import expm


def cycle():
    """Positive weighted graph with isolated spectral thresholds for the test."""
    rng = np.random.default_rng(1249)
    weights = rng.uniform(.3, 1.7, (18, 18))
    weights = (weights + weights.T) / 2
    np.fill_diagonal(weights, 0.)
    degree = weights.sum(0)
    normalized = weights / np.sqrt(np.outer(degree, degree))
    return sparse.csr_matrix(normalized), np.eye(len(degree)) - normalized


class NumericsTest(unittest.TestCase):
    def test_sparse_solvers_against_independent_exponential(self):
        graph, lap = cycle()
        seed = np.linspace(-.3, .8, len(lap))
        for time in (.25, 4., 12.):
            reference = expm(-time * lap) @ seed
            scipy_lap = sparse.csr_matrix(lap)
            for engine in (Chebyshev(graph, (time,), 1e-12),
                           Krylov(scipy_lap, (time,), len(lap)),
                           Krylov(scipy_lap, (time,), len(lap), .12)):
                np.testing.assert_allclose(engine.apply(seed)[:, 0], reference,
                                           atol=2e-9, rtol=2e-9)

    def test_row_bound_and_early_return_set(self):
        graph, lap = cycle()
        scipy_lap = sparse.csr_matrix(lap)
        values, vectors = np.linalg.eigh(lap)
        count, time, steps = 8, 64., 8
        eig, basis, rho, lower, _, _ = spectral_floor(scipy_lap, values, vectors, count)
        cached = np.exp(-time * lower) * row_norms(scipy_lap, basis, lower, rho, steps)
        oracle = expm(-time * lap)
        rng = np.random.default_rng(118)
        accepted = 0
        for seed in rng.uniform(0, 1, (20, len(lap))):
            coeff = basis.T @ seed
            approx = basis @ (np.exp(-time * eig) * coeff)
            bound = cached * np.linalg.norm(seed - basis @ coeff) + time * rho * np.linalg.norm(seed)
            exact = oracle @ seed
            self.assertTrue(np.all(np.abs(approx - exact) <= bound + 1e-12))
            candidate, _ = boundary(approx)
            outside = np.ones(len(lap), dtype=bool)
            outside[candidate] = False
            if np.min(approx[candidate] - bound[candidate]) > np.max(approx[outside] + bound[outside]):
                self.assertEqual(set(candidate), set(np.argsort(-exact)[:10]))
                accepted += 1
            returned, _ = polynomial_page(graph, seed, 4.)
            self.assertEqual(set(returned), set(np.argsort(-(expm(-4.*lap) @ seed))[:10]))
        self.assertGreater(accepted, 0)

    def test_tie_requires_fallback_and_stable_order(self):
        graph = sparse.csr_matrix((12, 12))
        seed = np.ones(12)
        _, gap = boundary(seed)
        self.assertEqual(gap, 0.)
        # This uses the public numeric fallback rather than treating a tie as certified.
        ids, degree = polynomial_page(graph, seed, 4.)
        self.assertEqual(degree, 511)
        np.testing.assert_array_equal(ids, np.arange(10))

    def test_ambiguous_spectral_cutoff_rejected(self):
        _, lap = cycle()
        values, vectors = np.linalg.eigh(lap)
        with patch("graph_retrieval_adaptive_audit.inertia_below", return_value=(4, 1.)):
            with self.assertRaises(AssertionError):
                spectral_floor(sparse.csr_matrix(lap), values, vectors, 8)


if __name__ == "__main__":
    unittest.main()
