"""Time the fixed-graph certificate from Qdrant lookup through reranking."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from threading import local
from time import perf_counter

import numpy as np
import requests
from scipy import sparse

from graph_hierarchical_audit import project
from graph_qdrant_system_audit import make_collection, qdrant, result_page, seed_from
from graph_regional_audit import (
    K, TIME, Chebyshev, DATASETS, polynomial_page, regional_page, row_norms, slow_modes, spectral_floor,
)
from graph_residual_audit import RANK, compact_heat_diagonal, diagonal_page, prepare_regions
from graph_retrieval_shift_audit import normalized_graph, read_case


METHODS = ('HNSW', 'full-heat', 'regional-euler', 'regional-diagonal')


def audit(client, base, name, repeats):
    index, queries, labels = read_case(name)
    vectors = queries.tolist()
    path = make_collection(client, base, name, index)
    start = perf_counter()
    graph, _ = normalized_graph(index)
    graph = ((graph + graph.T) * .5).tocsr()
    lap = sparse.eye(len(index), format='csr') - graph
    eigen, modes, _ = slow_modes(lap, RANK + 1)
    eig, basis, coupling, cut, _, _ = spectral_floor(lap, eigen, modes, RANK)
    discount = np.exp(-.5 * TIME * eig)
    features = np.ascontiguousarray(basis * discount)
    shared_seconds = perf_counter() - start
    start = perf_counter()
    depth = min(32, int(TIME * (2 - cut) / np.log(2 / cut)))
    eta = np.exp(-TIME * cut) * row_norms(lap, basis, cut, coupling, depth)
    regions, packed = prepare_regions(features, eta)
    old_seconds = perf_counter() - start
    start = perf_counter()
    diagonal, degree = compact_heat_diagonal(graph, features, coupling)
    diagonal_regions, diagonal_packed = prepare_regions(features, diagonal)
    print(name, 'sidecar shared / euler / compact diagonal seconds',
          np.round([shared_seconds, old_seconds, perf_counter() - start], 4).tolist(),
          'diagonal degree', degree, 'both sidecars same scoring-layout bytes',
          basis.nbytes + features.nbytes + discount.nbytes + eta.nbytes + regions.bytes, flush=True)

    native = [result_page(client, base, path, vector) for vector in vectors]
    reference = Chebyshev(graph, (TIME,), 5e-13)
    true = np.column_stack([reference.apply(seed_from(points, len(index)))[:, 0] for points in native])
    pages = np.argsort(-true, axis=0, kind='stable')[:K].T
    for ids, page in ((np.array([points[0] for points in native]), 'native'), (pages, 'heat')):
        mean_positive = np.mean(np.take_along_axis(labels, ids, axis=1) > 0)
        print(name, page, 'raw annotated top-10 positive fraction', round(float(mean_positive), 5), flush=True)

    state = local()
    clients = []

    def initialize():
        state.session = requests.Session()
        state.session.trust_env = False
        clients.append(state.session)

    def run(task):
        method, query = task
        start = perf_counter()
        points = result_page(state.session, base, path, vectors[query])
        lookup = perf_counter()
        early = False
        if method == 'HNSW':
            output, expected = points[0], native[query][0]
        else:
            seed = seed_from(points, len(index))
            output, expected = None, pages[query]
            if method != 'full-heat':
                coeff, unresolved, slack = project(seed, basis, discount, coupling)
                if method == 'regional-euler':
                    output = regional_page(features, eta, regions, coeff, unresolved, slack, packed=packed)[0]
                else:
                    output = diagonal_page(features, diagonal, diagonal_regions, diagonal_packed, seed, coeff, slack)
            early = output is not None
            if not early:
                output = polynomial_page(graph, seed, TIME)[0]
        finish = perf_counter()
        np.testing.assert_array_equal(np.sort(output), np.sort(expected))
        return (1e3 * (finish - start), 1e3 * (finish - lookup), early)

    for workers in (1, 4):
        rng = np.random.default_rng(7823)
        times = {method: [] for method in METHODS}
        elapsed = dict.fromkeys(METHODS, 0.)
        with ThreadPoolExecutor(max_workers=workers, initializer=initialize) as pool:
            list(pool.map(run, [('HNSW', number) for number in range(12)]))
            for _ in range(repeats):
                for method in rng.permutation(METHODS):
                    work = [(method, number) for number in rng.permutation(len(queries))]
                    start = perf_counter()
                    times[method].extend(pool.map(run, work))
                    elapsed[method] += perf_counter() - start
        for session in clients:
            session.close()
        clients.clear()
        for method in METHODS:
            latency, rerank, early = np.asarray(times[method]).T
            print(name, workers, 'workers', method, 'requests', len(latency), 'wrong 0',
                  'mean/P95/P99 total ms', np.round([latency.mean(), *np.quantile(latency, (.95, .99))], 4).tolist(),
                  'mean rerank ms', round(float(rerank.mean()), 4), 'early', int(early.sum()),
                  'requests/s', round(len(latency) / elapsed[method], 2), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, choices=(3, 5), default=3)
    parser.add_argument('--dataset', choices=DATASETS, action='append')
    args = parser.parse_args()
    with qdrant() as (session, url):
        for dataset in args.dataset or DATASETS:
            audit(session, url, dataset, args.repeats)
