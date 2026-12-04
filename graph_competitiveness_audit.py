"""Benchmark the frozen regional scorer, cache-size controls and offline build."""
from argparse import ArgumentParser
import ctypes
import gzip
from hashlib import file_digest
from pathlib import Path
import struct
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from graph_boundary_refinement import pooled_world
from graph_frontier_audit import mnist_pixels
from graph_hierarchical_audit import project
from graph_retrieval_shift_audit import normalized_graph, query_seeds, ranking
from graph_regional_audit import (
    K, ROUNDING_SLACK, TIME, Chebyshev, DATASETS, full_page, partition_regions,
    polynomial_page, query_groups, regional_page, row_norms, slow_modes, spectral_floor, world,
)


RANK = 192
LEAF = 128


def working_set_mib():
    if sys.platform != 'win32':
        return None

    class Counters(ctypes.Structure):
        _fields_ = [('size', ctypes.c_ulong), ('faults', ctypes.c_ulong)] + [
            (name, ctypes.c_size_t) for name in ('peak_working_set', 'working_set', 'peak_paged',
                                                'paged', 'peak_nonpaged', 'nonpaged', 'pagefile',
                                                'peak_pagefile')]

    info = Counters()
    info.size = ctypes.sizeof(info)
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = ctypes.c_void_p
    read = ctypes.windll.psapi.GetProcessMemoryInfo
    read.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong)
    if not read(current(), ctypes.byref(info), info.size):
        return None
    return np.round(np.array([info.working_set, info.peak_working_set]) / 2**20, 2).tolist()


def sparse_floor(lap, shift, count):
    """A posteriori shifted-eigenvalue bound from a sparse symmetric surrogate."""
    shifted = (lap - shift * sparse.eye(len(lap.indptr) - 1, format='csr')).tocsr()
    start = perf_counter()
    lu = splu(shifted.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.,
              options={'SymmetricMode': True, 'Equil': False})
    factor_ms = 1e3 * (perf_counter() - start)
    if not np.array_equal(lu.perm_r, lu.perm_c):
        raise ArithmeticError('row and column permutations differ')
    diag = lu.U.diagonal()
    lower = lu.L.tocsr()
    if np.any(diag == 0) or np.count_nonzero(diag < 0) != count:
        raise ArithmeticError('surrogate has unexpected inertia')
    if lower.nnz > 5_000_000:
        raise ArithmeticError('surrogate exceeds the bounded verification fill budget')

    order = np.argsort(lu.perm_r)
    target = shifted[order, :][:, order]
    lower_transpose = lower.T.tocsr()
    weighted = lower.multiply(diag).tocsr()
    start = perf_counter()
    residual_norm = 0.
    for begin in range(0, lap.shape[0], 48):
        section = slice(begin, begin + 48)
        residual = target[section] - weighted[section] @ lower_transpose
        row_sum = np.asarray(abs(residual).sum(axis=1)).ravel()
        residual_norm = max(residual_norm, float(row_sum.max()))

    absolute = abs(lower)
    product_norm = float((absolute @ (np.abs(diag) * np.asarray(absolute.sum(axis=0)).ravel())).max())
    target_norm = float(np.asarray(abs(target).sum(axis=1)).max()) + abs(shift) + 1.
    # Bound matrix product, diagonal subtraction, row summation and norm evaluation
    # in binary64 arithmetic, assuming normal-range finite intermediate values.
    budget = (4 * lap.shape[0] + 32) * np.finfo(np.float64).eps
    allowance = budget / (1. - budget) * (product_norm + target_norm)
    error = residual_norm + allowance + ROUNDING_SLACK
    if not np.isfinite(error) or error <= 0.:
        raise ArithmeticError('non-finite surrogate residual')
    verify_ms = 1e3 * (perf_counter() - start)
    return shift - error, (factor_ms, verify_ms, lower.nnz, residual_norm, error)


def cache_arrays(lap, eig, basis, coupling, cut):
    depth = min(32, int(TIME * (2 - cut) / np.log(2 / cut)))
    assert depth >= 0 and depth * np.log(2 / cut) <= TIME * (2 - cut)
    eta = np.exp(-TIME * cut) * row_norms(lap, basis, cut, coupling, depth)
    discount = np.exp(-.5 * TIME * eig)
    weighted = np.ascontiguousarray(basis * discount)
    return basis, eta, discount, weighted, coupling


def build(name, lap, eigen, modes, rank):
    start = perf_counter()
    eig, basis, coupling, cut, dense_ms, min_pivot = spectral_floor(lap, eigen, modes, rank)
    timing = perf_counter()
    cache = cache_arrays(lap, eig, basis, coupling, cut)
    print(name, 'rank', rank, 'dense LDL / sensitivity / cache build ms',
          np.round([dense_ms, 1e3 * (perf_counter() - timing), 1e3 * (perf_counter() - start)], 3).tolist(),
          'dense matrix MiB', round(8 * lap.shape[0]**2 / 2**20, 3),
          'cut / pivot', [float(cut), min_pivot], 'process RSS / peak MiB', working_set_mib(), flush=True)
    return cache


def mnist_labels(path, count, md5):
    with path.open('rb') as source:
        if file_digest(source, 'md5').hexdigest() != md5:
            raise ValueError(f'Unexpected MNIST label checksum for {path.name}')
    with gzip.open(path, 'rb') as source:
        if struct.unpack('>2I', source.read(8)) != (2049, count):
            raise ValueError(f'Unexpected MNIST label header for {path.name}')
        labels = np.frombuffer(source.read(), dtype=np.uint8)
    if len(labels) != count or labels.max() >= 10:
        raise ValueError(f'Invalid MNIST labels for {path.name}')
    return labels


def digit_world(directory):
    rng = np.random.default_rng(6099)
    train = mnist_pixels(directory / 'train-images-idx3-ubyte.gz', 60000,
                         '440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609')
    test = mnist_pixels(directory / 't10k-images-idx3-ubyte.gz', 10000,
                        '8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6')
    train_labels = mnist_labels(directory / 'train-labels-idx1-ubyte.gz', 60000,
                                'd53e105ee54ea40749a09fcbcd1e9432')
    test_labels = mnist_labels(directory / 't10k-labels-idx1-ubyte.gz', 10000,
                               'ec29112dd5afa0611ce80d1b7f02629c')
    gallery_ids = np.sort(np.concatenate([rng.choice(np.flatnonzero(train_labels == digit), 1000, replace=False)
                                          for digit in range(10)]))
    query_ids = np.sort(np.concatenate([rng.choice(np.flatnonzero(test_labels == digit), 10, replace=False)
                                        for digit in range(10)]))
    gallery, queries = train[gallery_ids], test[query_ids]
    for data in (gallery, queries):
        data /= np.maximum(np.linalg.norm(data, axis=1, keepdims=True), 1e-10)
    graph, degree = normalized_graph(gallery)
    graph = ((graph + graph.T) * .5).tocsr()
    lap = sparse.eye(len(gallery), format='csr') - graph
    sim, seed, _ = query_seeds(gallery, queries)
    labels = 2 * (test_labels[query_ids, None] == train_labels[gallery_ids]).astype(np.int8)
    return graph, lap, sim, seed, labels, degree


def load_world(name, mnist=None):
    start = perf_counter()
    if name == 'pooled':
        data = pooled_world()
    elif name == 'mnist':
        data = digit_world(mnist)
    else:
        data = world(name)
    graph, lap, _, sources, _, _ = data
    print(name, 'world prep seconds / graph nnz / rows / queries', round(perf_counter() - start, 3),
          graph.nnz, len(lap.indptr) - 1, len(sources), flush=True)
    limit = 12_000
    if lap.shape[0] > limit:
        raise ValueError('laptop audit limited to 12,000 rows')
    return data


def sparse_build_trial(name, mnist=None):
    graph, lap, _, sources, _, _ = load_world(name, mnist)
    start = perf_counter()
    eigen, modes, _ = slow_modes(lap, RANK + 1)
    basis = np.asfortranarray(modes[:, :RANK])
    eig = eigen[:RANK]
    print(name, 'spectrum seconds', round(perf_counter() - start, 3), flush=True)
    coupling = 2 * np.linalg.norm(lap @ basis - basis * eig, 'fro') + ROUNDING_SLACK
    shift = .5 * (eigen[RANK] + eigen[RANK - 1])
    start = perf_counter()
    lower, stats = sparse_floor(lap, float(shift), RANK)
    total_check = 1e3 * (perf_counter() - start)
    cut = lower - coupling
    if cut <= eig[-1] + 2 * coupling:
        raise ArithmeticError('verified tail bound does not separate the retained modes')
    print(name, 'factor ms / residual verification ms / L nnz / computed residual / total error',
          [float(value) for value in stats], 'tail cutoff', cut,
          'whole sparse check ms', round(total_check, 3),
          'process RSS / peak MiB', working_set_mib(), flush=True)
    start = perf_counter()
    basis, eta, discount, weighted, coupling = cache_arrays(lap, eig, basis, coupling, cut)
    regions = partition_regions(weighted, eta, LEAF)
    packed = weighted[regions.order], eta[regions.order]
    print(name, 'sensitivity and region layout seconds', round(perf_counter() - start, 3),
          'process RSS / peak MiB', working_set_mib(), flush=True)
    reference = Chebyshev(graph, (TIME,), 5e-13)
    early = 0
    for seed in sources:
        coeff, residual, slack = project(seed, basis, discount, coupling)
        actual = reference.apply(seed)[:, 0]
        assert np.all(np.abs(actual - weighted @ coeff) <= eta * residual + slack)
        page, _ = regional_page(weighted, eta, regions, coeff, residual, slack, packed=packed)
        early += page is not None
        if page is None:
            page = polynomial_page(graph, seed, TIME)[0]
        np.testing.assert_array_equal(np.sort(page), np.sort(np.argsort(-actual, kind='stable')[:K]))
    print(name, 'sparse-only built and checked / early / wrong', len(sources), early, 0, flush=True)


def compare(name, repeats, verify_sparse, mnist=None):
    graph, lap, similarities, sources, labels, _ = load_world(name, mnist)
    n = lap.shape[0]
    # Layout uses the same balanced split into 64 or 128 leaves at these sizes.
    leaves = 1 << (int(np.ceil(n / LEAF)) - 1).bit_length()
    # Three width-RANK arrays, two float vectors and one packed permutation table.
    metadata = 8 * (leaves * (3 * RANK + 2) + leaves + 1 + n)
    extra = metadata // (16 * n + 8)
    start = perf_counter()
    # Preserve the same eigensolver request as the frozen 192-mode layout. A
    # wider Ritz request can select a different basis in a repeated eigenspace.
    eigen, modes, _ = slow_modes(lap, RANK + 1)
    print(name, 'spectrum seconds / rank computed', round(perf_counter() - start, 3), len(eigen), flush=True)
    primary = build(name, lap, eigen, modes, RANK)
    basis, eta, discount, weighted, coupling = primary
    start = perf_counter()
    regions = partition_regions(weighted, eta, LEAF)
    packed = np.ascontiguousarray(weighted[regions.order]), eta[regions.order]
    print(name, 'offline regional layout ms / leaf count / extra cache modes',
          round(1e3 * (perf_counter() - start), 3), len(regions.radii), extra, flush=True)
    assert regions.bytes == metadata
    if extra:
        start = perf_counter()
        expanded_eigen, expanded_modes, _ = slow_modes(lap, RANK + extra + 1)
        print(name, 'comparison spectrum seconds / rank computed',
              round(perf_counter() - start, 3), len(expanded_eigen), flush=True)
        high = build(name, lap, expanded_eigen, expanded_modes, RANK + extra)
    else:
        high = primary
    if verify_sparse:
        shift = float((eigen[RANK] + eigen[RANK - 1]) / 2)
        try:
            bound, stats = sparse_floor(lap, shift, RANK)
            bound -= coupling
            if bound <= eigen[RANK - 1] + 2 * coupling:
                raise ArithmeticError('verified tail bound does not separate the retained modes')
        except (ArithmeticError, RuntimeError) as error:
            print(name, 'sparse check failed:', str(error), flush=True)
        else:
            print(name, 'sparse cut / dense cut / signed-block comparison',
                  bound, shift - coupling - 1e-9, 'same inertia',
                  'factor ms / verify ms / factor nnz / residual / allowance-inclusive error',
                  [float(value) for value in stats], 'process RSS / peak MiB', working_set_mib(), flush=True)

    reference = Chebyshev(graph, (TIME,), 5e-13)
    true = np.column_stack([reference.apply(seed)[:, 0] for seed in sources])
    _, pages = ranking(true, labels)
    for locale, block in zip(DATASETS if name == 'pooled' else (name,),
                             np.array_split(np.arange(len(sources)), 2 if name == 'pooled' else 1)):
        locale_labels = labels[block]
        base_metrics, _ = ranking(similarities[:, block], locale_labels)
        heat_metrics, _ = ranking(true[:, block], locale_labels)
        print(locale, 'quality cosine and heat [medium and hard x mAP and Prec@10] %',
              np.round(100 * np.nanmean(base_metrics, axis=0), 3).tolist(),
              np.round(100 * np.nanmean(heat_metrics, axis=0), 3).tolist(), flush=True)

    order = np.arange(n)
    stages = ('full-192', 'region-192', f'full-{RANK + extra}', 'chebyshev')
    latency = np.empty((len(stages), repeats, len(sources)))
    rows = np.empty((len(stages), len(sources)))
    accepted = np.empty((len(stages), len(sources)), dtype=bool)
    rng = np.random.default_rng(70931)
    for rep in range(repeats):
        for query in rng.permutation(len(sources)):
            seed = sources[query]
            for method in rng.permutation(len(stages)):
                start = perf_counter()
                if method == 3:
                    page = None
                    visited = 0
                else:
                    b, error, discounts, features, rho = high if method == 2 else primary
                    coeff, residual, slack = project(seed, b, discounts, rho)
                    if method == 1:
                        page, visited = regional_page(features, error, regions, coeff, residual, slack,
                                                      packed=packed)
                    else:
                        page = full_page(features, error, order, coeff, residual, slack)
                        visited = n
                early = page is not None
                if not early:
                    page = polynomial_page(graph, seed, TIME)[0]
                latency[method, rep, query] = 1e3 * (perf_counter() - start)
                np.testing.assert_array_equal(np.sort(page), np.sort(pages[query]))
                rows[method, query] = visited
                accepted[method, query] = early
    groups = query_groups(labels)
    sizes = np.bincount(groups)
    bootstrap = rng.integers(0, len(sizes), (5000, len(sizes)))
    for index, method in enumerate(stages):
        times = latency[index]
        delta = (latency[2] - times).mean(axis=0)
        grouped = np.bincount(groups, weights=delta)
        draws = grouped[bootstrap].sum(axis=1) / sizes[bootstrap].sum(axis=1)
        cache = 0 if index == 3 else sum(array.nbytes for array in (high[:4] if index == 2 else primary[:4]))
        if index == 1:
            cache += regions.bytes
        print(name, method, 'mean / P95 / P99 latency ms',
              np.round([times.mean(), *np.quantile(times, (.95, .99))], 4).tolist(),
              'scored % / certified / target errors',
              [round(float(100 * rows[index].mean() / n), 3), int(accepted[index].sum()), 0],
              'online cache KiB', round(cache / 1024, 2),
              'paired savings against memory-matched full / grouped 95% interval ms',
              [round(float(delta.mean()), 4), np.round(np.quantile(draws, (.025, .975)), 4).tolist()], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=(*DATASETS, 'pooled', 'mnist'), required=True)
    parser.add_argument('--mnist', type=Path, help='MNIST directory with the official image and label archives')
    parser.add_argument('--repeats', choices=(3, 5, 7), type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--sparse-build', action='store_true')
    mode.add_argument('--sparse-only', action='store_true')
    args = parser.parse_args()
    if args.dataset == 'mnist' and args.mnist is None:
        parser.error('--dataset mnist requires --mnist')
    if args.sparse_only:
        sparse_build_trial(args.dataset, args.mnist)
    else:
        compare(args.dataset, args.repeats, args.sparse_build, args.mnist)
