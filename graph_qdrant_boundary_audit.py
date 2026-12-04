"""Measure short-diffusion candidates and latency on a local Qdrant instance."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from threading import local
from time import perf_counter

import numpy as np
import requests

from graph_boundary_refinement import build_tail_cache, shortlist
from graph_qdrant_system_audit import make_collection, qdrant, result_page, seed_from
from graph_retrieval_adaptive_audit import query_groups
from graph_retrieval_shift_audit import Chebyshev, DATASETS, normalized_graph, ranking, read_case


TIME = 4.
METHODS = ('HNSW', 'Chebyshev', 'Inverted correction', 'Capped local correction')


def metrics(latency, elapsed, stages):
    return {
        'requests/s': round(len(latency) / elapsed, 3),
        'mean/p50/p95/p99 ms': np.round([np.mean(latency), *np.quantile(latency, (.5, .95, .99))], 4).tolist(),
        'tail accepts': sum(stage == 'tail' for stage in stages),
    }


def audit(client, base, name, repetitions, width):
    index, queries, labels = read_case(name)
    path = make_collection(client, base, name, index)
    vectors = queries.tolist()
    graph, _ = normalized_graph(index)
    graph = ((graph + graph.T) * .5).tocsr()
    start = perf_counter()
    cache = build_tail_cache(graph, TIME, depth=4, width=width)
    inverted = cache.inverted()
    print(name, 'tail cache width/seconds/MiB', width, round(perf_counter() - start, 3),
          round(cache.nbytes / 2**20, 4), flush=True)
    baseline = [result_page(client, base, path, vector) for vector in vectors]
    oracle = Chebyshev(graph, (TIME,), 5e-13)
    heat = np.column_stack([oracle.apply(seed_from(row, len(index)))[:, 0] for row in baseline])
    heat_quality, pages = ranking(heat, labels)
    native = np.array([row[0] for row in baseline])
    native_positive = np.mean(np.take_along_axis(labels, native, axis=1) > 0, axis=1)
    heat_positive = np.mean(np.take_along_axis(labels, pages, axis=1) > 0, axis=1)
    groups = query_groups(labels)
    outcomes = heat_positive - native_positive
    size = np.bincount(groups)
    differences = np.bincount(groups, weights=outcomes)
    samples = np.random.default_rng(531).integers(0, len(size), size=(5000, len(size)))
    values = differences[samples].sum(axis=1) / size[samples].sum(axis=1)
    print(name, 'raw top-10 positive % original / short heat',
          np.round(100 * np.array([native_positive.mean(), heat_positive.mean()]), 4).tolist(),
          'short-heat hard mAP %', round(100 * np.nanmean(heat_quality[:, 1, 0]), 4),
          'paired grouped bootstrap 95% interval pp', np.round(100 * np.quantile(values, (.025, .975)), 4).tolist(),
          'query groups', len(size), flush=True)
    state = local()

    def initialize():
        state.session = requests.Session()
        state.session.trust_env = False

    def one_request(task):
        method, query = task
        start = perf_counter()
        result = result_page(state.session, base, path, vectors[query])
        stage = None
        if method == 'HNSW':
            output = result[0]
            expected = native[query]
        else:
            seed = seed_from(result, len(index))
            procedure = {'Chebyshev': 'polynomial-2', 'Inverted correction': 'inverted',
                         'Capped local correction': 'capped'}[method]
            output, stage, _, _ = shortlist(graph, seed, TIME, cache, procedure, inverted)
            expected = pages[query]
        duration = (perf_counter() - start) * 1000
        np.testing.assert_array_equal(np.sort(output), np.sort(expected))
        return duration, stage

    for workers in (1, 4):
        rng = np.random.default_rng(3924)
        times = {method: [] for method in METHODS}
        elapsed = dict.fromkeys(METHODS, 0.)
        stages = {method: [] for method in METHODS}
        with ThreadPoolExecutor(max_workers=workers, initializer=initialize) as pool:
            list(pool.map(one_request, [('HNSW', index) for index in range(16)]))
            for _ in range(repetitions):
                for method in rng.permutation(METHODS):
                    workload = [(method, index) for index in rng.permutation(len(vectors))]
                    start = perf_counter()
                    observations = list(pool.map(one_request, workload))
                    elapsed[method] += perf_counter() - start
                    latency, stage = zip(*observations)
                    times[method].extend(latency)
                    stages[method].extend(stage)
        for method in METHODS:
            print(name, workers, 'workers', method, 'requests', len(times[method]), 'mismatches 0',
                  metrics(times[method], elapsed[method], stages[method]), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, default=6)
    parser.add_argument('--width', type=int, choices=(32, 64), default=32)
    args = parser.parse_args()
    with qdrant() as (session, url):
        for gallery in DATASETS:
            audit(session, url, gallery, args.repeats, args.width)
