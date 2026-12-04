"""Test the certificate on YFCC image vectors and measure 100k graph feasibility."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh, expm_multiply

from graph_competitiveness_audit import working_set_mib
from graph_hierarchical_audit import project
from graph_regional_audit import K, TIME, Chebyshev, polynomial_page, regional_page, row_norms, slow_modes, spectral_floor
from graph_residual_audit import RANK, compact_heat_diagonal, diagonal_page, polynomial_diagonal, prepare_regions
from graph_retrieval_shift_audit import normalized_graph, query_seeds


def image_prefix(path, total, rows):
    with path.open('rb') as stream:
        header = np.fromfile(stream, dtype='<u4', count=2)
        if header.tolist() != [total, 192]:
            raise ValueError(f'Unexpected YFCC header in {path.name}: {header}')
        pixels = np.fromfile(stream, dtype=np.uint8, count=rows * 192)
    if len(pixels) != rows * 192:
        raise ValueError(f'Incomplete YFCC prefix in {path.name}')
    features = pixels.reshape(rows, 192).astype(np.float32) - 127.5
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return np.ascontiguousarray(features / norms)


def bounded_spectrum(lap, seconds=60.):
    start = perf_counter()
    calls = 0

    def apply(vector):
        nonlocal calls
        if perf_counter() - start > seconds:
            raise TimeoutError('CPU pilot budget reached')
        calls += 1
        return lap @ vector

    operator = LinearOperator(lap.shape, matvec=apply, dtype=np.float64)
    try:
        values = eigsh(operator, which='SA', k=RANK, ncv=RANK + 32, maxiter=120,
                       tol=1e-9, v0=np.random.default_rng(817).normal(size=lap.shape[0]),
                       return_eigenvectors=False)
    except (TimeoutError, ArpackNoConvergence) as failure:
        print('YFCC', lap.shape[0], 'matrix-free Ritz pilot', type(failure).__name__,
              'matvecs / seconds', calls, round(perf_counter() - start, 4), flush=True)
    else:
        print('YFCC', lap.shape[0], 'matrix-free Ritz values / matvecs / seconds',
              len(values), calls, round(perf_counter() - start, 4), flush=True)


def profile_large_offline(graph, lap):
    coefficients = Chebyshev(graph, (TIME,), 1e-8).coeff[:, 0]
    sampled = np.linspace(0, graph.shape[0] - 1, 128, dtype=np.intp)
    start = perf_counter()
    values = polynomial_diagonal(graph, coefficients, sampled)
    seconds = perf_counter() - start
    print('YFCC', graph.shape[0], 'profiled diagonal rows / seconds / linear block estimate seconds',
          len(sampled), round(seconds, 4), round(seconds * graph.shape[0] / len(sampled), 1),
          'minimum sampled diagonal', float(values.min()), 'RSS / peak MiB', working_set_mib(), flush=True)
    bounded_spectrum(lap)


def scale_audit(gallery_file, query_file, count):
    query_count = 70 if count == 10_000 else 48
    index = image_prefix(gallery_file, 10_000_000, count)
    queries = image_prefix(query_file, 100_000, query_count)
    start = perf_counter()
    graph, degree = normalized_graph(index)
    graph = ((graph + graph.T) * .5).tocsr()
    graph.eliminate_zeros()
    lap = sparse.eye(count, format='csr') - graph
    seconds = perf_counter() - start
    components = connected_components(graph, return_labels=False)
    isolates = np.count_nonzero(degree == 0)
    print('YFCC', count, 'graph build seconds / nonzeros / connected components / isolates',
          round(seconds, 4), graph.nnz, components, int(isolates),
          'process working set / peak MiB', working_set_mib(), flush=True)
    similarities, seeds, lookup_ms = query_seeds(index, queries)
    del similarities
    reference = Chebyshev(graph, (TIME,), 5e-13)
    start = perf_counter()
    true = np.column_stack([reference.apply(seed)[:, 0] for seed in seeds])
    print('YFCC', count, 'reference seconds / median exact cosine seed ms',
          round(perf_counter() - start, 4), round(float(lookup_ms), 4), flush=True)
    probes = np.linspace(0, query_count - 1, 6, dtype=int)
    independent = expm_multiply(-TIME * lap, seeds[probes].T, traceA=-TIME * lap.diagonal().sum())
    np.testing.assert_allclose(true[:, probes], independent, rtol=0, atol=2e-11)
    top = np.argsort(-true, axis=0, kind='stable')[:K + 1].T
    row = np.arange(query_count)
    gaps = true[top[:, K - 1], row] - true[top[:, K], row]
    certified_target = gaps > 2e-10
    print('YFCC', count, 'untied reference pages / total; minimum top10 gap; independent max error',
          int(certified_target.sum()), query_count, float(gaps.min()),
          float(np.max(np.abs(true[:, probes] - independent))), flush=True)
    methods = ['full-heat']
    if count == 10_000:
        start = perf_counter()
        eigen, modes, _ = slow_modes(lap, RANK + 1)
        eig, basis, coupling, cut, dense_ms, _ = spectral_floor(lap, eigen, modes, RANK)
        discount = np.exp(-.5 * TIME * eig)
        features = np.ascontiguousarray(basis * discount)
        print('YFCC', count, 'spectral prep seconds / dense LDL ms / tail cutoff',
              round(perf_counter() - start, 4), round(dense_ms, 3), cut, flush=True)
        depth = min(32, int(TIME * (2 - cut) / np.log(2 / cut)))
        start = perf_counter()
        eta = np.exp(-TIME * cut) * row_norms(lap, basis, cut, coupling, depth)
        regions, packed = prepare_regions(features, eta)
        old_seconds = perf_counter() - start
        start = perf_counter()
        diagonal, order = compact_heat_diagonal(graph, features, coupling)
        diagonal_regions, diagonal_packed = prepare_regions(features, diagonal)
        print('YFCC', count, 'euler / diagonal offline seconds / diagonal degree',
              round(old_seconds, 4), round(perf_counter() - start, 4), order, flush=True)
        for i, seed in enumerate(seeds):
            coeff, _, slack = project(seed, basis, discount, coupling)
            active = np.flatnonzero(seed)
            radius = float(diagonal[active] @ np.abs(seed[active]))
            assert np.all(np.abs(true[:, i] - features @ coeff) <= diagonal * radius + slack + 2e-12)
        methods.extend(('regional-euler', 'regional-diagonal'))
    else:
        print('YFCC', count, 'spectral cache not built, dense single-matrix bytes', 8 * count**2, flush=True)

    latency = {method: [] for method in methods}
    early = dict.fromkeys(methods, 0)
    wrong_unambiguous = dict.fromkeys(methods, 0)
    wrong_score = dict.fromkeys(methods, 0)
    rng = np.random.default_rng(7593)
    repeats = 3 if count == 10_000 else 1
    for repeat in range(repeats):
        for i in rng.permutation(query_count):
            seed = seeds[i]
            for method in rng.permutation(methods):
                start = perf_counter()
                page = None
                if method != 'full-heat':
                    coeff, unresolved, slack = project(seed, basis, discount, coupling)
                    if method == 'regional-euler':
                        page = regional_page(features, eta, regions, coeff, unresolved, slack, packed=packed)[0]
                    else:
                        page = diagonal_page(features, diagonal, diagonal_regions, diagonal_packed, seed, coeff, slack)
                if page is not None:
                    early[method] += repeat == 0
                else:
                    page = polynomial_page(graph, seed, TIME)[0]
                latency[method].append(1e3 * (perf_counter() - start))
                wrong = not np.array_equal(np.sort(page), np.sort(top[i, :K]))
                wrong_unambiguous[method] += certified_target[i] and wrong
                wrong_score[method] += np.min(true[page, i]) < true[top[i, K - 1], i] - 2e-10
    for method, values in latency.items():
        print('YFCC', count, method, 'early / wrong untied / wrong scores / requests',
              early[method], wrong_unambiguous[method], wrong_score[method], len(values),
              'mean/P95/P99 ms', np.round([np.mean(values), *np.quantile(values, (.95, .99))], 5).tolist(),
              'process working set / peak MiB', working_set_mib(), flush=True)
        assert wrong_unambiguous[method] == wrong_score[method] == 0
    if count == 100_000:
        profile_large_offline(graph, lap)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--gallery', required=True, type=Path)
    parser.add_argument('--queries', required=True, type=Path)
    parser.add_argument('--size', type=int, choices=(10_000, 100_000), required=True)
    args = parser.parse_args()
    scale_audit(args.gallery, args.queries, args.size)
