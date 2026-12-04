"""Audit stronger spectral baselines and a bounded-cost pair certificate."""
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

from graph_retrieval_adaptive_audit import (
    K, ROUNDING_SLACK, boundary, row_norms, spectral_floor, world,
)
from graph_retrieval_shift_audit import Chebyshev, DATASETS, slow_modes


EXTRA_MODES = 32
MAX_OUTSIDERS = 64
SCALES = (4., 16., 64.)


def sketch(lap, basis, extra, cut, steps, norms):
    # Compute V^T M^h Q e_i by transposing Q M^h V. V consists of omitted modes.
    transformed = extra.copy()
    for _ in range(steps):
        transformed = (1. + cut / 2.) * transformed - .5 * (lap @ transformed)
    features = transformed - basis @ (basis.T @ transformed)
    beyond = np.sqrt(np.maximum(0., norms**2 - np.einsum('ij,ij->i', features, features)))
    return features, beyond


def certify_pairs(scores, top, bounds, features, beyond, multiplier, slack):
    """Check only outsiders whose intervals overlap any shortlisted image."""
    upper = scores + bounds
    upper[top] = -np.inf
    outsiders = np.flatnonzero(upper >= np.min(scores[top] - bounds[top]))
    if len(outsiders) > MAX_OUTSIDERS:
        return False, len(outsiders)
    difference = features[top, None, :] - features[outsiders][None, :, :]
    pair_norm = np.hypot(np.linalg.norm(difference, axis=2),
                         beyond[top, None] + beyond[outsiders][None, :])
    difference_bound = pair_norm * multiplier + slack
    separate_bound = bounds[top, None] + bounds[outsiders][None, :]
    gaps = scores[top, None] - scores[outsiders][None, :]
    return bool(np.all(gaps > np.minimum(difference_bound, separate_bound))), len(outsiders)


def audit(name):
    graph, lap, _, seeds, _, _ = world(name)
    start = perf_counter()
    eigen, full_basis, _ = slow_modes(lap, 192 + EXTRA_MODES + 1)
    print(name, 'basis seconds', round(perf_counter() - start, 3), flush=True)
    heat = Chebyshev(graph, SCALES, 5e-13)
    references = np.stack([heat.apply(seed) for seed in seeds])
    for index, time in enumerate(SCALES):
        check = expm_multiply(-time * lap, seeds[42])
        np.testing.assert_allclose(references[42, :, index], check, rtol=0, atol=2e-11)
    for rank in (96, 96 + EXTRA_MODES, 192, 192 + EXTRA_MODES):
        values, basis, coupling, cut, inertia_ms, pivot = spectral_floor(lap, eigen, full_basis, rank)
        projection = np.sqrt(np.maximum(0., 1. - np.einsum('ij,ij->i', basis, basis)))
        with_pairs = rank in (96, 192)
        for index, time in enumerate(SCALES):
            steps = min(32, int(time * (2. - cut) / np.log(2. / cut)))
            assert steps * np.log(2. / cut) <= time * (2. - cut)
            start = perf_counter()
            euler = row_norms(lap, basis, cut, coupling, steps) if steps else projection
            decay = np.exp(-time * cut)
            delta = .5 * steps * (1. + cut / 2.)**max(steps - 1, 0) * coupling
            if with_pairs:
                features, beyond = sketch(
                    lap, basis, full_basis[:, rank:rank + EXTRA_MODES], cut, steps, euler,
                )
            discounts = np.exp(-time * values)
            methods = ('same-cache-max', 'projection', 'euler', 'pairs')
            passed = {key: 0 for key in methods}
            fallback_errors = {key: 0 for key in methods}
            bare_errors = pair_added = overflow = 0
            local_sizes = []
            prep_ms = (perf_counter() - start) * 1000.
            for seed, exact in zip(seeds, references[:, :, index]):
                support = np.flatnonzero(seed)
                coeff = basis[support].T @ seed[support]
                scores = basis @ (discounts * coeff)
                magnitude = np.linalg.norm(seed)
                residual = np.sqrt(max(0., magnitude**2 - coeff @ coeff))
                top, gap = boundary(scores)
                target, _ = boundary(exact)
                wrong = not np.array_equal(np.sort(top), np.sort(target))
                bare_errors += wrong
                slack = time * coupling * magnitude + ROUNDING_SLACK
                gaussian = decay * residual
                upper = {}
                for key, norms in (
                    ('same-cache-max', np.full(len(scores), euler.max())),
                    ('projection', projection), ('euler', euler),
                ):
                    bounds = norms * gaussian + slack
                    assert np.all(np.abs(scores - exact) <= bounds + 1e-10)
                    outsiders = scores + bounds
                    outsiders[top] = -np.inf
                    upper[key] = np.min(scores[top] - bounds[top]) > outsiders.max()
                if with_pairs:
                    upper['pairs'] = upper['euler']
                    if not upper['euler']:
                        pair_slack = np.sqrt(2.) * (time * coupling * magnitude + delta * gaussian)
                        pair_slack += 2. * ROUNDING_SLACK
                        hit, size = certify_pairs(
                            scores, top, euler * gaussian + slack, features, beyond,
                            gaussian, pair_slack,
                        )
                        upper['pairs'] = hit
                        pair_added += hit
                        overflow += size > MAX_OUTSIDERS
                        local_sizes.append(size)
                for method, accepted in upper.items():
                    passed[method] += accepted
                    fallback_errors[method] += wrong and not accepted
                    assert not (wrong and accepted), (name, time, rank, method, gap)
            print(name, time, rank, 'steps', steps, 'bare errors', bare_errors,
                  'accepted', passed if with_pairs else {k: passed[k] for k in methods[:-1]},
                  'caught errors', fallback_errors if with_pairs else {k: fallback_errors[k] for k in methods[:-1]},
                  'extra pair passes/overflow', [pair_added, overflow] if with_pairs else None,
                  'pair outsiders median/p95', np.round(np.quantile(local_sizes, [.5, .95]), 1).tolist()
                  if local_sizes else [], 'inertia/cache ms', [round(inertia_ms, 1), round(prep_ms, 1)],
                  'cut/pivot', [round(cut, 5), round(pivot, 6)], flush=True)


if __name__ == '__main__':
    for gallery in DATASETS:
        audit(gallery)
