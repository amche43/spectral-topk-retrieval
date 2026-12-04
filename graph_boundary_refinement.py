"""Evaluate selective tail correction for the Chebyshev heat-kernel page."""
from argparse import ArgumentParser
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from graph_retrieval_adaptive_audit import K, ROUNDING_SLACK, boundary, polynomial_weights, world
from graph_retrieval_shift_audit import (
    Chebyshev, DATASETS, normalized_graph, query_seeds, ranking, read_case,
)
from scipy import sparse
from scipy.sparse.linalg import expm_multiply

MAX_CACHED_TERMS = 8192


@dataclass
class TailCache:
    columns: np.ndarray
    weights: np.ndarray
    row_norm: np.ndarray
    omitted_norm: np.ndarray
    omitted_max: np.ndarray
    remainder: float
    depth: int

    @property
    def nbytes(self):
        return sum(array.nbytes for array in (
            self.columns, self.weights, self.row_norm, self.omitted_norm, self.omitted_max
        ))

    def refine(self, seed, rows):
        terms = seed[self.columns[rows]]
        correction = np.einsum('ij,ij->i', self.weights[rows], terms)
        return correction, self.remaining_bound(seed, rows, np.abs(terms).sum(axis=1))

    def remaining_bound(self, seed, rows, cached_l1):
        magnitude, norm = np.abs(seed).sum(), np.linalg.norm(seed)
        # Use the full query l2 norm for a stable upper bound. The l1 bound can
        # exclude entries whose coefficients are cached and used in the correction.
        missing_l1 = np.maximum(0., magnitude - cached_l1) + ROUNDING_SLACK
        return np.minimum(self.omitted_norm[rows] * norm,
                          self.omitted_max[rows] * missing_l1) + self.remainder * norm

    def inverted(self):
        n, width = self.columns.shape
        pointers = np.arange(0, (n + 1) * width, width, dtype=np.int32)
        matrix = sparse.csr_matrix((self.weights.ravel(), self.columns.ravel(), pointers), shape=(n, n))
        return matrix.tocsc()

    def refine_inverted(self, seed, inverted):
        active = np.flatnonzero(seed)
        start, stop = inverted.indptr[active], inverted.indptr[active + 1]
        counts = stop - start
        base = np.cumsum(counts) - counts
        points = np.arange(counts.sum()) + np.repeat(start - base, counts)
        values = np.repeat(seed[active], counts)
        rows = inverted.indices[points]
        correction = np.bincount(rows, inverted.data[points] * values, minlength=len(seed))
        cached_l1 = np.bincount(rows, np.abs(values), minlength=len(seed))
        return correction, self.remaining_bound(seed, slice(None), cached_l1)


def trace_tail(graph, time, degree, stop, first, last):
    """Return consecutive columns of the finite residual polynomial."""
    coeff, _ = polynomial_weights(time)
    older = np.zeros((graph.shape[0], last - first))
    older[np.arange(first, last), np.arange(last - first)] = 1.
    current = graph @ older
    result = coeff[1] * current if degree == 0 else np.zeros_like(older)
    for order in range(2, stop + 1):
        older, current = current, 2. * (graph @ current) - older
        if order > degree:
            result += coeff[order] * current
    return result.T


def build_tail_cache(graph, time, depth, width=32, block_size=64):
    # The graph is symmetric. Columns of the residual operator supply its rows.
    # Bound the infinite tail separately from the sparsification of this block.
    _, tail = polynomial_weights(time)
    stop = int(np.flatnonzero(tail < 5e-13)[0])
    n = graph.shape[0]
    if not (depth == 0 or 2 <= depth < stop) or width < 1 or n <= K:
        raise ValueError('Tail caching requires a valid prefix, positive width and more than ten vertices')
    width = min(width, n - 1)
    columns = np.empty((n, width), dtype=np.int32)
    weights = np.empty((n, width))
    row_norm, missing_norm, missing_max = np.empty((3, n))
    for first in range(0, n, block_size):
        last = min(first + block_size, n)
        block = trace_tail(graph, time, depth, stop, first, last)
        rows = np.arange(last - first)[:, None]
        row_norm[first:last] = np.linalg.norm(block, axis=1)
        choices = np.argpartition(-np.abs(block), width - 1, axis=1)[:, :width]
        columns[first:last] = choices
        weights[first:last] = block[rows, choices]
        block[rows, choices] = 0.
        missing_norm[first:last] = np.linalg.norm(block, axis=1)
        missing_max[first:last] = np.abs(block).max(axis=1)
    return TailCache(columns, weights, row_norm, missing_norm, missing_max,
                     float(tail[stop]) + 5e-13, depth)


class QueryPolynomial:
    def __init__(self, graph, seed, time, initialize=True):
        self.graph = graph
        self.coeff, self.tail = polynomial_weights(time)
        self.norm = np.linalg.norm(seed)
        self.previous = seed
        self.current = seed
        self.scores = self.coeff[0] * seed
        self.degree = 0
        if initialize:
            self.advance(1)

    def advance(self, depth):
        if self.degree == 0 and depth > 0:
            self.current = self.graph @ self.previous
            self.scores += self.coeff[1] * self.current
            self.degree = 1
        for order in range(self.degree + 1, depth + 1):
            self.previous, self.current = self.current, 2. * (self.graph @ self.current) - self.previous
            self.scores += self.coeff[order] * self.current
        self.degree = depth

    def finish(self, stride=4):
        # Continue the prefix rather than rerunning the graph multiplications.
        for degree in range(((self.degree // stride) + 1) * stride, len(self.coeff), stride):
            self.advance(degree)
            top, gap = boundary(self.scores)
            if gap > np.sqrt(2.) * (self.tail[degree] * self.norm + ROUNDING_SLACK):
                return top, True
        self.advance(len(self.coeff) - 1)
        return np.argsort(-self.scores, kind='stable')[:K], False


def remaining(interval_lo, interval_hi, k):
    """Find definite members and the interval-overlapping candidate set."""
    size = len(interval_lo)
    if size == k:
        return np.arange(size), np.empty(0, dtype=np.intp)
    drop_threshold = np.partition(interval_lo, size - k)[size - k]
    lock_threshold = np.partition(interval_hi, size - k - 1)[size - k - 1]
    locked = interval_lo > lock_threshold
    possible = (interval_hi >= drop_threshold) & ~locked
    return np.flatnonzero(locked), np.flatnonzero(possible)


def certificate(scores, bounds, k):
    """Test membership with a strict lower versus upper separation."""
    if len(scores) == k:
        return np.arange(k)
    top = np.argpartition(-scores, k - 1)[:k]
    upper = scores + bounds
    upper[top] = -np.inf
    return top if np.min(scores[top] - bounds[top]) > np.max(upper) else None


def shortlist(graph, seed, time, cache, method, inverted=None):
    state = QueryPolynomial(graph, seed, time, initialize=cache.depth > 0)
    if method in ('polynomial', 'polynomial-2'):
        ids, certified = state.finish(stride=2 if method == 'polynomial-2' else 4)
        return ids, 'full' if certified else 'unresolved', 0, state.degree
    state.advance(cache.depth)
    bounds = (cache.row_norm + cache.remainder) * state.norm + ROUNDING_SLACK
    top = certificate(state.scores, bounds, K)
    if top is not None:
        return top, 'prefix', 0, state.degree
    if method == 'inverted':
        correction, refined = cache.refine_inverted(seed, inverted)
        top = certificate(state.scores + correction, refined + ROUNDING_SLACK, K)
        if top is not None:
            return top, 'tail', 0, state.degree
        ids, certified = state.finish()
        return ids, 'full' if certified else 'unresolved', 0, state.degree
    rows = np.arange(len(seed))
    if method in ('local', 'capped'):
        locked, rows = remaining(state.scores - bounds, state.scores + bounds, K)
    else:
        locked = np.empty(0, dtype=np.intp)
    if method != 'row-only':
        if len(locked) + len(rows) == K:
            return np.concatenate((locked, rows)), 'prefix', 0, state.degree
        if method == 'capped' and len(rows) * cache.columns.shape[1] > MAX_CACHED_TERMS:
            ids, certified = state.finish()
            return ids, 'budget' if certified else 'unresolved', 0, state.degree
        correction, refined = cache.refine(seed, rows)
        top = certificate(state.scores[rows] + correction, refined + ROUNDING_SLACK, K - len(locked))
        if top is not None:
            return np.concatenate((locked, rows[top])), 'tail', len(rows), state.degree
    ids, certified = state.finish()
    touched = len(rows) if method != 'row-only' else 0
    return ids, 'full' if certified else 'unresolved', touched, state.degree


def summarize_quality(similarities, exact, labels, name, time):
    for title, scores in (('cosine', similarities), ('heat', exact)):
        stats, ids = ranking(scores, labels)
        relevance = np.take_along_axis(labels, ids, axis=1)
        print(name, time, title, 'hard mAP / raw top-10 positives',
              np.round(100 * np.array([np.nanmean(stats[:, 1, 0]), np.mean(relevance > 0)]), 4).tolist(),
              flush=True)


def pooled_world():
    oxford, paris = (read_case(name) for name in DATASETS)
    gallery = np.concatenate([oxford[0], paris[0]])
    queries = np.concatenate([oxford[1], paris[1]])
    cross_city = np.zeros((len(queries), len(gallery)), dtype=np.int8)
    cross_city[:len(oxford[1]), :len(oxford[0])] = oxford[2]
    cross_city[len(oxford[1]):, len(oxford[0]):] = paris[2]
    start = perf_counter()
    graph, degree = normalized_graph(gallery)
    graph = ((graph + graph.T) * .5).tocsr()
    lap = sparse.eye(len(gallery), format='csr') - graph
    print('pooled graph', len(gallery), 'nodes', graph.nnz, 'nonzeros',
          'build seconds', round(perf_counter() - start, 3), flush=True)
    similarities, seeds, _ = query_seeds(gallery, queries)
    return graph, lap, similarities, seeds, cross_city, degree


def audit(name, settings, repeats, width):
    graph, lap, similarities, seeds, labels, _ = pooled_world() if name == 'pooled' else world(name)
    for time, depth in settings:
        reference = Chebyshev(graph, (time,), 5e-13)
        exact = np.column_stack([reference.apply(seed)[:, 0] for seed in seeds])
        probes = list(range(len(seeds))) if time == 4. else [0, 17, 42, 69]
        independent = expm_multiply(-time * lap, seeds[probes].T)
        np.testing.assert_allclose(exact[:, probes], independent, rtol=0, atol=2e-11)
        target = np.sort(np.argsort(-exact, axis=0, kind='stable')[:K], axis=0).T
        if name == 'pooled':
            for section, selected in zip(DATASETS, np.array_split(np.arange(len(seeds)), len(DATASETS))):
                summarize_quality(similarities[:, selected], exact[:, selected], labels[selected],
                                  f'pooled-{section}', time)
        else:
            summarize_quality(similarities, exact, labels, name, time)
        start = perf_counter()
        cache = build_tail_cache(graph, time, depth, width)
        inverted = cache.inverted()
        print(name, time, 'depth / width', [depth, width], 'cache MiB', round(cache.nbytes / 2**20, 4),
              'setup seconds', round(perf_counter() - start, 3), flush=True)
        for seed, values in zip(seeds, exact.T):
            state = QueryPolynomial(graph, seed, time, initialize=depth > 0)
            state.advance(depth)
            bound = (cache.row_norm + cache.remainder) * state.norm + ROUNDING_SLACK
            assert np.all(np.abs(state.scores - values) <= bound)
            correction, left = cache.refine(seed, slice(None))
            assert np.all(np.abs(state.scores + correction - values) <= left + ROUNDING_SLACK)
            inverse_score, inverse_bound = cache.refine_inverted(seed, inverted)
            np.testing.assert_allclose(inverse_score, correction, rtol=0, atol=1e-12)
            np.testing.assert_allclose(inverse_bound, left, rtol=0, atol=1e-12)
        flavors = ('polynomial', 'polynomial-2', 'row-only', 'all', 'inverted', 'local', 'capped')
        timings = {key: [] for key in flavors}
        counts = {key: {stage: 0 for stage in ('prefix', 'tail', 'full', 'budget', 'unresolved')}
                  for key in flavors}
        candidate_counts = {key: [] for key in flavors}
        degrees = {key: [] for key in flavors}
        tail_repairs = {key: 0 for key in flavors}
        rng = np.random.default_rng(124)
        prefix_errors = []
        for j, seed in enumerate(seeds):
            state = QueryPolynomial(graph, seed, time, initialize=depth > 0)
            state.advance(depth)
            prefix_errors.append(not np.array_equal(np.sort(boundary(state.scores)[0]), target[j]))
        print(name, time, 'unverified prefix errors', sum(prefix_errors), 'of', len(seeds), flush=True)
        for repeat in range(repeats):
            for j in rng.permutation(len(seeds)):
                for key in rng.permutation(flavors):
                    start = perf_counter()
                    ids, stage, rows, order = shortlist(graph, seeds[j], time, cache, key, inverted)
                    timings[key].append(1000 * (perf_counter() - start))
                    assert np.array_equal(np.sort(ids), target[j]), (name, time, key, j, stage)
                    if repeat == 0:
                        counts[key][stage] += 1
                        tail_repairs[key] += int(stage == 'tail' and prefix_errors[j])
                        degrees[key].append(order)
                        if rows:
                            candidate_counts[key].append(rows)
        for key in flavors:
            rows = candidate_counts[key]
            print(name, time, key, counts[key], 'wrong 0', 'prefix errors repaired by tail', tail_repairs[key],
                  'median/p95 refinement size',
                  np.round(np.quantile(rows, [.5, .95]), 1).tolist() if rows else [],
                  'median degree', float(np.median(degrees[key])), 'mean/p50/p95/p99 ms',
                  np.round([np.mean(timings[key]), *np.quantile(timings[key], [.5, .95, .99])], 4).tolist(),
                  flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--gallery', choices=DATASETS)
    parser.add_argument('--pooled', action='store_true')
    parser.add_argument('--time', type=int, choices=(4, 16, 64))
    parser.add_argument('--depth', type=int, choices=(0, 2, 4))
    args = parser.parse_args()
    if args.depth is not None and args.time != 4:
        parser.error('--depth is only supported for the t=4 sensitivity experiment')
    if args.pooled and (args.gallery is not None or args.time != 4):
        parser.error('--pooled requires --time 4 and does not take --gallery')
    settings = ((4., 4), (16., 8), (64., 16))
    if args.time is not None:
        settings = tuple(setting for setting in settings if setting[0] == args.time)
    if args.depth is not None:
        settings = ((4., args.depth),)
    names = ('pooled',) if args.pooled else ((args.gallery,) if args.gallery else DATASETS)
    for name in names:
        audit(name, settings, args.repeats, args.width)


if __name__ == '__main__':
    main()
