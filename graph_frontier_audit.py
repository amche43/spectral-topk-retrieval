"""Compare dense, frontier, and error-budgeted heat-kernel top-ten evaluation."""
from argparse import ArgumentParser
from dataclasses import dataclass
import gzip
from hashlib import file_digest
from pathlib import Path
import struct
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import expm_multiply
from scipy.spatial import cKDTree

from graph_boundary_refinement import QueryPolynomial, pooled_world
from graph_retrieval_adaptive_audit import K, ROUNDING_SLACK, boundary, polynomial_weights
from graph_retrieval_shift_audit import Chebyshev


METHODS = ('dense', 'component', 'frontier', 'switch', 'budget')
EDGE_SWITCH = .12
MAX_ORDER = 96


@dataclass
class Page:
    ids: np.ndarray
    degree: int
    edges: int
    candidates: int
    dropped: int = 0
    switched: bool = False
    certified: bool = True
    replayed: bool = False
    replay_ms: float = 0.


def sparse_signal(n, indices, values):
    return sparse.csc_matrix((values, indices, [0, len(indices)]), shape=(n, 1))


def sparse_page(scores):
    """Zero is a conservative score for unvisited nodes, including box ties."""
    if scores.nnz < K:
        return np.empty(0, dtype=np.intp), 0.
    values = scores.data
    top = np.argpartition(-values, K - 1)[:K]
    minimum = float(values[top].min())
    if len(values) == K:
        return scores.indices[top], minimum
    threshold = float(np.partition(values, len(values) - K - 1)[len(values) - K - 1])
    return scores.indices[top], minimum - max(0., threshold)


def tail_amplification(coeff):
    """Bound the effect of one recurrence error on every future partial score."""
    orders = np.arange(1, MAX_ORDER + 1)
    return np.array([np.dot(coeff[i:MAX_ORDER + 1], orders[:MAX_ORDER - i + 1])
                     for i in orders])


def frontier_page(graph, columns, seed, time, method, amplification, checkpoint=None,
                  *, budget_fraction=.10):
    n = graph.shape[0]
    coeff, tail = polynomial_weights(time)
    norm = np.linalg.norm(seed)
    active = np.flatnonzero(seed)
    prev = sparse_signal(n, active, seed[active])
    cur = prev
    scores = coeff[0] * prev
    first_order = 1
    if checkpoint is not None:
        first_order, prev, cur, scores = checkpoint
    degrees = np.diff(columns.indptr)
    touched, discarded = 0, 0
    error, budget = 0., 0.
    exact_checkpoint = None

    def replay():
        start = perf_counter()
        page = frontier_page(graph, columns, seed, time, 'switch', amplification, exact_checkpoint)
        page.replay_ms = 1000. * (perf_counter() - start)
        page.edges += touched
        page.dropped = discarded
        page.replayed = True
        return page

    for order in range(first_order, MAX_ORDER + 1):
        edges = int(degrees[cur.indices].sum())
        if method in ('switch', 'budget') and edges > EDGE_SWITCH * graph.nnz:
            # Continue the already computed recurrence. Its past drop budget
            # remains valid when the subsequent steps are evaluated densely.
            state = QueryPolynomial(graph, seed, time, initialize=False)
            state.previous = prev.toarray().ravel()
            state.current = cur.toarray().ravel()
            state.scores = scores.toarray().ravel()
            state.degree = order - 1
            for degree in range(order, MAX_ORDER + 1):
                state.advance(degree)
                touched += graph.nnz
                if degree % 2:
                    continue
                ids, gap = boundary(state.scores)
                if gap > np.sqrt(2.) * (tail[degree] * norm + error + ROUNDING_SLACK):
                    return Page(ids, degree, touched, n, discarded, switched=True)
                if error > 0. and tail[degree] * norm <= 2. * error:
                    return replay()
            break
        next_value = columns @ cur
        if order > 1:
            next_value = 2. * next_value - prev
        touched += edges
        next_value.eliminate_zeros()
        weight = amplification[order - 1]
        if method == 'budget' and next_value.nnz and weight > 0. and budget > error:
            # Give this step at most a quarter of the remaining score-error
            # allowance. The measured droppings, not this forecast, enter the bound.
            limit = .25 * (budget - error) / (weight * np.sqrt(next_value.nnz))
            omit = np.abs(next_value.data) < limit
            if exact_checkpoint is None and np.any(omit):
                exact_checkpoint = (order, prev, cur, scores)
            error += weight * np.linalg.norm(next_value.data[omit])
            discarded += int(omit.sum())
            next_value.data[omit] = 0.
            next_value.eliminate_zeros()
        prev, cur = cur, next_value
        scores = scores + coeff[order] * cur
        if order % 2 == 0:
            ids, gap = sparse_page(scores)
            if gap > np.sqrt(2.) * (tail[order] * norm + error + ROUNDING_SLACK):
                return Page(ids, order, touched, scores.nnz, discarded)
            if error > 0. and tail[order] * norm <= 2. * error:
                return replay()
            budget = max(budget, budget_fraction * gap)
    # Rare unresolved ties can use the same high-accuracy full score as the audit.
    reference = Chebyshev(graph, (time,), 5e-13)
    values = reference.apply(seed)[:, 0]
    return Page(np.argsort(-values, kind='stable')[:K], MAX_ORDER,
                touched + (len(reference.coeff) - 1) * graph.nnz, n, discarded,
                certified=False)


def evaluate(graph, columns, seed, time, method, amplification):
    if method in ('dense', 'component'):
        state = QueryPolynomial(graph, seed, time)
        ids, certified = state.finish(stride=2)
        return Page(ids, state.degree, state.degree * graph.nnz, len(seed), certified=certified)
    return frontier_page(graph, columns, seed, time, method, amplification)


def component_plans(graph, queries):
    """Remove disconnected, unseeded components when a compact matrix is useful."""
    _, labels = connected_components(graph, directed=False)
    plans, memory = {}, 0
    for seed in queries:
        keys = tuple(np.unique(labels[seed != 0.]))
        if keys not in plans:
            region = np.flatnonzero(np.isin(labels, keys))
            plans[keys] = None
            if K < len(region) <= .85 * len(seed) and memory < graph.nnz:
                local_graph = graph[region, :][:, region]
                if memory + local_graph.nnz <= graph.nnz:
                    plans[keys] = region, local_graph
                    memory += local_graph.nnz
        yield plans[keys]


def scaled_graph(graph, copies, bridge_count, bridge_weight):
    """Connect exact copies of a measured graph with deterministic stress edges."""
    if copies == 1:
        return graph
    n = graph.shape[0]
    rng = np.random.default_rng(1883)
    result = sparse.block_diag([graph] * copies, format='csr')
    endpoints = rng.choice(np.flatnonzero(np.diff(graph.indptr)), bridge_count, replace=False)
    starts = (np.arange(copies - 1)[:, None] * n + endpoints).ravel()
    ends = ((np.arange(copies - 1)[:, None] + 1) * n + rng.permutation(endpoints)).ravel()
    links = sparse.csr_matrix((np.full(len(starts), bridge_weight), (starts, ends)), shape=result.shape)
    result += links + links.T
    return result


def renormalize_stress(graph, degree, copies, bridge_count, bridge_weight):
    if copies == 1:
        return graph
    scale = np.sqrt(np.where(degree > 0., degree, 1.))
    raw = sparse.diags(scale) @ graph @ sparse.diags(scale)
    extended = scaled_graph(raw.tocsr(), copies, bridge_count, bridge_weight)
    return symmetric_normalize(extended)


def symmetric_normalize(adjacency):
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    norm = sparse.diags(1. / np.sqrt(np.where(degree > 0., degree, 1.)))
    normalized = (norm @ adjacency @ norm).tocsr()
    return ((normalized + normalized.T) * .5).tocsr()


def mnist_pixels(path, size, expected_sha):
    with path.open('rb') as raw:
        digest = file_digest(raw, 'sha256').hexdigest()
    if digest != expected_sha:
        raise ValueError(f'Unexpected MNIST checksum for {path.name}')
    with gzip.open(path, 'rb') as stream:
        header = struct.unpack('>4I', stream.read(16))
        if header != (2051, size, 28, 28):
            raise ValueError(f'Unexpected IDX image header for {path.name}')
        pixels = np.frombuffer(stream.read(), dtype=np.uint8)
    return pixels.reshape(size, 7, 4, 7, 4).mean(axis=(2, 4), dtype=np.float32).reshape(size, 49)


def mnist_graph(directory, query_count, *, heldout=False, return_degree=False):
    start = perf_counter()
    train = mnist_pixels(
        directory / 'train-images-idx3-ubyte.gz', 60000,
        '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
    )
    test = mnist_pixels(
        directory / 't10k-images-idx3-ubyte.gz', 10000,
        '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    )
    selected = np.random.default_rng(472).choice(len(test), query_count, replace=False)
    if heldout:
        available = np.setdiff1d(np.arange(len(test)), selected)
        selected = np.random.default_rng(919).choice(available, query_count, replace=False)
    mean = train.mean(axis=0)
    train -= mean
    _, vectors = np.linalg.eigh(train.T @ train)
    axes = vectors[:, -12:]
    points = train @ axes
    tree = cKDTree(points)
    distances, indices = tree.query(points, k=21, eps=.5, workers=2)
    rows = np.repeat(np.arange(len(train)), 21)
    flat_indices = indices.ravel()
    keep = rows != flat_indices
    spread = float(np.median(distances[:, -1]))
    edges = sparse.csr_matrix(
        (np.exp(-(distances.ravel()[keep] / spread)**2), (rows[keep], flat_indices[keep])),
        shape=(len(train), len(train)),
    )
    adjacency = edges.minimum(edges.T)
    graph = symmetric_normalize(adjacency)
    distance, near = tree.query((test[selected] - mean) @ axes, k=10, eps=.5, workers=2)
    seeds = np.zeros((query_count, len(train)))
    seeds[np.arange(query_count)[:, None], near] = np.exp(-(distance / spread)**2)
    print('MNIST image graph', len(train), 'nodes', graph.nnz, 'nonzeros',
          'descriptor and graph seconds', round(perf_counter() - start, 3), flush=True)
    if return_degree:
        return graph, seeds, np.asarray(adjacency.sum(axis=1)).ravel()
    return graph, seeds


def audited_queries(graph, base_seeds, copies):
    rng = np.random.default_rng(452)
    live = np.atleast_1d(rng.choice(copies, len(base_seeds)))
    for component, query in zip(live, base_seeds):
        seed = np.zeros(graph.shape[0])
        seed[component * len(query):(component + 1) * len(query)] = query
        yield seed


def benchmark(graph, base_seeds, copies, time, repeats, bridge_count, bridge_weight):
    columns = graph.tocsc()
    coeff, _ = polynomial_weights(time)
    amplification = tail_amplification(coeff)
    exact = Chebyshev(graph, (time,), 5e-13)
    lap = sparse.eye(graph.shape[0], format='csr') - graph
    queries = list(audited_queries(graph, base_seeds, copies))
    start = perf_counter()
    regions = list(component_plans(graph, queries))
    component_ms = 1000. * (perf_counter() - start)
    pages = []
    for index, seed in enumerate(queries):
        score = exact.apply(seed)[:, 0]
        if index in (0, len(queries) // 2, len(queries) - 1):
            np.testing.assert_allclose(score, expm_multiply(-time * lap, seed),
                                       rtol=0, atol=2e-11)
        pages.append(np.sort(np.argsort(-score, kind='stable')[:K]))
    logs = {method: [] for method in METHODS}
    measurements = {method: [] for method in METHODS}
    rng = np.random.default_rng(778)
    for repeat in range(repeats):
        for index in rng.permutation(len(queries)):
            for method in rng.permutation(METHODS):
                start = perf_counter()
                plan = regions[index] if method == 'component' else None
                if plan is None:
                    result = evaluate(graph, columns, queries[index], time, method, amplification)
                else:
                    region, local_graph = plan
                    result = evaluate(local_graph, None, queries[index][region], time, method, amplification)
                    result.ids = region[result.ids]
                    if not result.certified:
                        result = evaluate(graph, None, queries[index], time, method, amplification)
                elapsed = (perf_counter() - start) * 1000.
                np.testing.assert_array_equal(np.sort(result.ids), pages[index],
                                              err_msg=f'{copies}/{time}/{method}/{index}')
                measurements[method].append(elapsed)
                if repeat == 0:
                    logs[method].append(result)
    print('copies / bridges / bridge weight / nodes / edges / time / queries / repeats',
          copies, bridge_count if copies > 1 else 0, bridge_weight if copies > 1 else 0, graph.shape[0],
          graph.nnz, time, len(queries), repeats, flush=True)
    print('component baseline compact queries / plan ms', sum(plan is not None for plan in regions),
          round(component_ms, 3), flush=True)
    for method in METHODS:
        runs, ms = logs[method], measurements[method]
        print(method, 'mean/p50/p95 ms',
              np.round([np.mean(ms), *np.quantile(ms, (.5, .95))], 4).tolist(),
              'median edges / check candidates / degree',
              [int(np.median([getattr(run, attr) for run in runs]))
               for attr in ('edges', 'candidates', 'degree')],
              'queries using switch / dropping entries / replay / certified',
              [sum(run.switched for run in runs), sum(run.dropped > 0 for run in runs),
               sum(run.replayed for run in runs),
               sum(run.certified for run in runs)], 'wrong 0', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--copies', type=int, nargs='+', choices=(1, 5, 9), default=(1, 5, 9))
    parser.add_argument('--times', type=float, nargs='+', choices=(4., 16.), default=(4., 16.))
    parser.add_argument('--queries', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--bridges', type=int, choices=(32, 512, 2048), default=512)
    parser.add_argument('--bridge-weight', type=float, choices=(.08, 1.), default=.08)
    parser.add_argument('--mnist', type=Path, help='Directory containing both official MNIST image archives')
    args = parser.parse_args()
    if not 1 <= args.queries <= 64 or not 1 <= args.repeats <= 5:
        parser.error('Use 1–64 queries and 1–5 repeats for the bounded-memory audit.')
    if args.mnist is not None:
        graph, seeds = mnist_graph(args.mnist, args.queries)
        for time in args.times:
            benchmark(graph, seeds, 1, time, args.repeats, 0, 0.)
        return
    graph, _, _, seeds, _, degree = pooled_world()
    indices = np.random.default_rng(472).choice(len(seeds), args.queries, replace=False)
    for copies in args.copies:
        extended = renormalize_stress(graph, degree, copies, args.bridges, args.bridge_weight)
        for time in args.times:
            benchmark(extended, seeds[indices], copies, time, args.repeats, args.bridges, args.bridge_weight)


if __name__ == '__main__':
    main()
