import unittest
from unittest.mock import patch

import numpy as np

from graph_boundary_refinement import build_tail_cache, remaining, shortlist
from graph_frontier_audit import evaluate, sparse_page, sparse_signal, tail_amplification
from graph_numerics import Chebyshev, Krylov
from graph_retrieval_adaptive_audit import (boundary, polynomial_page, polynomial_weights, row_norms,
                                            spectral_floor)
from graph_spectral_boundary_audit import certify_pairs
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

    def test_sparse_tail_matches_reference_and_inverted_cache(self):
        graph, lap = cycle()
        oracle = expm(-4. * lap)
        cache = build_tail_cache(graph, 4., depth=4, width=8, block_size=5)
        inverted = cache.inverted()
        rng = np.random.default_rng(347)
        for _ in range(15):
            seed = np.zeros(len(lap))
            seed[rng.choice(len(lap), 5, replace=False)] = rng.normal(size=5)
            expected = np.sort(np.argsort(-(oracle @ seed))[:10])
            row_values, row_bounds = cache.refine(seed, slice(None))
            column_values, column_bounds = cache.refine_inverted(seed, inverted)
            np.testing.assert_allclose(column_values, row_values, rtol=0, atol=1e-13)
            np.testing.assert_allclose(column_bounds, row_bounds, rtol=0, atol=1e-13)
            for method in ('polynomial-2', 'inverted', 'local', 'capped'):
                ids, status, _, _ = shortlist(graph, seed, 4., cache, method, inverted)
                self.assertNotEqual(status, 'unresolved')
                np.testing.assert_array_equal(np.sort(ids), expected)

    def test_interval_filter_keeps_boundary_ties(self):
        lo = np.array([8., 3., 2., -1.])
        hi = np.array([9., 4., 3., 2.])
        locked, candidates = remaining(lo, hi, 2)
        np.testing.assert_array_equal(locked, [0])
        np.testing.assert_array_equal(candidates, [1, 2])

    def test_pair_test_can_use_canceling_errors(self):
        values = np.array([1., .9, .2])
        bounds = np.array([.1, .1, .1])
        projection = np.array([[.1], [.1], [0.]])
        remaining_energy = np.zeros(3)
        self.assertLess(values[0] - bounds[0], values[1] + bounds[1])
        accepted, challengers = certify_pairs(
            values, np.array([0]), bounds, projection, remaining_energy, 1., 0.
        )
        self.assertTrue(accepted)
        self.assertEqual(challengers, 1)

    def test_sparse_frontier_cannot_ignore_implicit_zero_scores(self):
        scores = sparse_signal(20, np.arange(12), np.linspace(-1., -.4, 12))
        _, gap = sparse_page(scores)
        self.assertLess(gap, 0.)

    def test_exact_and_budgeted_frontiers_match_the_matrix_exponential(self):
        graph, lap = cycle()
        rng = np.random.default_rng(279)
        for time in (4., 16.):
            coeff, _ = polynomial_weights(time)
            amplification = tail_amplification(coeff)
            oracle = expm(-time * lap)
            for _ in range(5):
                seed = np.zeros(len(lap))
                seed[rng.choice(len(seed), 3, replace=False)] = rng.uniform(.8, 1.2, 3)
                expected = np.sort(np.argsort(-(oracle @ seed))[:10])
                for method in ('dense', 'frontier', 'switch', 'budget'):
                    result = evaluate(graph, graph.tocsc(), seed, time, method, amplification)
                    np.testing.assert_array_equal(np.sort(result.ids), expected)
                    self.assertTrue(result.certified)


if __name__ == "__main__":
    unittest.main()
