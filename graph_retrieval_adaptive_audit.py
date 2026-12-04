"""Assess query routing and top-ten stopping on RevisitOP without test labels online."""
from argparse import ArgumentParser
from functools import lru_cache
from time import perf_counter

import numpy as np

from graph_retrieval_shift_audit import (Chebyshev, DATASETS, EXPECTED, normalized_graph,
                                        query_seeds, ranking, read_case, slow_modes)
from scipy import sparse
from scipy.linalg.lapack import get_lapack_funcs
from scipy.sparse.csgraph import connected_components
from scipy.special import ive

SCALES = (4.,16.,64.)
K = 10
RANKS = (192,384)
ROUNDING_SLACK = 5e-10


def world(name):
    index,queries,labels = read_case(name)
    sim,sources,_ = query_seeds(index,queries)
    cosine,_ = ranking(sim,labels)
    np.testing.assert_allclose(100*np.nanmean(cosine,axis=0)[:,0],EXPECTED[name],atol=.05,rtol=0)
    graph,degree = normalized_graph(index)
    graph = ((graph+graph.T)*.5).tocsr()
    return graph,sparse.eye(len(index),format='csr')-graph,sim,sources,labels,degree


def query_groups(labels):
    # Only evaluation splits use relevance labels. Related views stay in the same fold.
    positive = (labels>0).astype('i')
    population = positive.sum(axis=1)
    overlap = positive@positive.T
    return connected_components(sparse.csr_matrix(
        (overlap>0)&(overlap>=.30*np.minimum.outer(population,population))),return_labels=True)[1]


def routing_data(name):
    graph,lap,sim,sources,labels,degree = world(name)
    heat = Chebyshev(graph,SCALES,5e-13)
    reference = np.stack([heat.apply(x) for x in sources],axis=1)
    stats = np.stack([ranking(reference[:,:,i],labels)[0][:,1,0] for i in range(len(SCALES))],axis=1)
    eigen,basis,_ = slow_modes(lap,128)
    signals,structural = [],[]
    for query,seed in enumerate(sources):
        top = np.sort(sim[:,query])[-21:][::-1]
        signals.append([top[0],top[:10].mean(),top[0]-top[9],top[9]-top[20]])
        active = np.flatnonzero(seed)
        norm = np.linalg.norm(seed)**2
        power = (basis[active].T@seed[active])**2/norm
        structural.append([seed@(graph@seed)/norm,
                           np.mean(np.log1p(degree[active])),
                           power[(eigen>1e-8)&(eigen<=1/64.)].sum(),
                           power[eigen<=1/16.].sum(),
                           power@np.exp(-128*eigen)])
    valid = np.isfinite(stats).all(axis=1)
    groups = query_groups(labels)[valid]
    features = np.array(signals)[valid]
    full = np.column_stack((signals,structural))[valid]
    return stats[valid],groups,features,full


def fit_route(train_features,train_scores,test_features):
    # Fit paired AP gains against short diffusion. Positive gain determines a switch.
    centre = train_features.mean(0)
    scale = np.maximum(train_features.std(0),1e-10)
    train = (train_features-centre)/scale
    gains = train_scores[:,1:]-train_scores[:,:1]
    prior = gains.mean(0)
    weights = np.linalg.solve(train.T@train+10*np.eye(train.shape[1]),train.T@(gains-prior))
    prediction = prior+(test_features-centre)/scale@weights
    return np.column_stack((np.zeros(len(test_features)),prediction)).argmax(1)


def routing_report(name,data,other):
    scores,groups,sim,full = data
    methods = {key:np.zeros(len(scores),dtype=int) for key in ('fixed-from-fold','similarity','spectral')}
    for group in np.unique(groups):
        test = groups==group
        train = ~test
        methods['fixed-from-fold'][test] = scores[train].mean(0).argmax()
        methods['similarity'][test] = fit_route(sim[train],scores[train],sim[test])
        methods['spectral'][test] = fit_route(full[train],scores[train],full[test])
    train_scores,_,train_sim,train_full = other
    methods['fixed-from-other-index'] = np.repeat(train_scores.mean(0).argmax(),len(scores))
    methods['transfer-similarity'] = fit_route(train_sim,train_scores,sim)
    methods['transfer-spectral'] = fit_route(train_full,train_scores,full)
    methods['oracle'] = scores.argmax(1)
    rows = np.arange(len(scores))
    print(name,'queries / related-query groups',len(scores),len(np.unique(groups)),
          'largest group',int(np.bincount(groups).max()),
          'fixed t=4/16/64 hard mAP',np.round(100*scores.mean(0),3).tolist(),flush=True)
    rng = np.random.default_rng(65)
    members = [groups==i for i in np.unique(groups)]
    samples = rng.integers(0,len(members),size=(5000,len(members)))
    seeds = scores[rows,methods['fixed-from-fold']]
    for key,actions in methods.items():
        result = scores[rows,actions]
        delta = result-seeds
        totals = np.array([delta[mask].sum() for mask in members])
        counts = np.array([mask.sum() for mask in members])
        boot = totals[samples].sum(1)/counts[samples].sum(1)
        print(name,key,'hard mAP',round(100*result.mean(),3),
              'counts t=4/16/64',np.bincount(actions,minlength=3).tolist(),
              'gain vs within-gallery fixed pp',round(100*delta.mean(),3),
              'group-bootstrap interval',np.round(100*np.quantile(boot,[.025,.975]),3).tolist(),
              'wins/losses of more than five pp',
              [int((delta>.05).sum()),int((delta<-.05).sum())],flush=True)


def inertia_below(lap,cut):
    """Count eigenvalues below cut by symmetric pivoted LDL in working precision."""
    matrix = lap.toarray(order='F')
    matrix.flat[::len(matrix)+1] -= cut
    factorize = get_lapack_funcs('sytrf',(matrix,))
    factor,pivots,info = factorize(matrix,lower=True,overwrite_a=True)
    if info!=0:
        raise ArithmeticError(f'LDL factorization returned {info}')
    blocks = []
    row = 0
    while row<len(pivots):
        if pivots[row]>0:
            blocks.append(factor[row,row])
            row += 1
        else:
            edge = factor[row+1,row]
            block = [[factor[row,row],edge],[edge,factor[row+1,row+1]]]
            blocks.extend(np.linalg.eigvalsh(block))
            row += 2
    diagonal = np.array(blocks)
    assert np.min(np.abs(diagonal)) > 1e-9
    return int(np.count_nonzero(diagonal<0)),float(np.min(np.abs(diagonal)))


def boundary(values):
    section = np.argpartition(-values,K)[:K+1]
    outside = section[np.argmin(values[section])]
    top = section[section!=outside]
    return top,float(values[top].min()-values[outside])


def spectral_page(lap,seed,time,eig,basis,cut,coupling,steps):
    support = np.flatnonzero(seed)
    coeff = basis[support].T@seed[support]
    scores = basis@(np.exp(-time*eig)*coeff)
    norm = np.linalg.norm(seed)
    unresolved = seed-basis@coeff
    gamma = 1.+cut/2
    # On the complementary subspace the shifted Euler factors majorize residual heat.
    for _ in range(steps):
        unresolved = gamma*unresolved-.5*(lap@unresolved)
    matrix_power_error = .5*steps*gamma**max(steps-1,0)*coupling*norm
    bound = np.exp(-time*cut)*(np.linalg.norm(unresolved)+matrix_power_error)
    bound += time*coupling*norm+ROUNDING_SLACK
    ids,gap = boundary(scores)
    return ids,gap,bound,scores


@lru_cache
def polynomial_weights(time):
    coeff = ive(np.arange(512),time)
    coeff[1:] *= 2
    return coeff,np.maximum(1-np.cumsum(coeff),0.)


def polynomial_page(graph,seed,time):
    coeff,tail = polynomial_weights(time)
    norm = np.linalg.norm(seed)
    older = seed
    current = graph@seed
    scores = coeff[0]*older+coeff[1]*current
    for degree in range(2,len(coeff)):
        older,current = current,2*(graph@current)-older
        scores += coeff[degree]*current
        if degree % 4 == 0:
            ids,gap = boundary(scores)
            if gap>np.sqrt(2)*(tail[degree]*norm+ROUNDING_SLACK):
                return ids,degree
    return np.argsort(-scores,kind='stable')[:K],len(coeff)-1


def spectral_floor(lap,eigen,u,count):
    basis = np.asfortranarray(u[:,:count])
    eig = eigen[:count]
    # Bound both the off-diagonal coupling and the small error in the stored Ritz block.
    coupling = 2*np.linalg.norm(lap@basis-basis*eig,'fro')+ROUNDING_SLACK
    cut = (eigen[count]+eig[-1])/2
    start = perf_counter()
    inertia,min_pivot = inertia_below(lap,cut)
    inertia_ms = (perf_counter()-start)*1000
    assert inertia==count and eig[-1]+2*coupling<cut
    return eig,basis,coupling,cut-coupling-1e-9,inertia_ms,min_pivot


def verify_spectral(name):
    graph,lap,_,sources,_,_ = world(name)
    time = 64.
    start = perf_counter()
    eigen,u,_ = slow_modes(lap,max(RANKS)+1)
    compute_ms = (perf_counter()-start)*1000
    heat = Chebyshev(graph,(time,),5e-13)
    exact = np.stack([heat.apply(x)[:,0] for x in sources])
    pages = np.sort(np.argsort(-exact,axis=1,kind='stable')[:,:K],axis=1)
    rng = np.random.default_rng(805)

    for count in RANKS:
        eig,basis,coupling,lower,inertia_ms,min_pivot = spectral_floor(lap,eigen,u,count)
        print(name,count,'offline eigen basis(385) ms',round(compute_ms,2),
              'LDL ms',round(inertia_ms,2),'verified inertia',count,
              'first omitted spectral lower bound',round(lower,8),
              'smallest abs LDL block eigenvalue',f'{min_pivot:.2g}',
              'basis MiB',round(basis.nbytes/2**20,2),flush=True)
        # Ensures exp(-t*d) <= (1-d/2)^steps throughout the omitted spectrum.
        assert 4*np.log(2/lower) <= time*(2-lower)

        timing = {0:[],4:[],'polynomial':[]}
        accepted = {0:[],4:[]}
        baselines = []
        for seed,target,reference in zip(sources,pages,exact):
            for key in rng.permutation(3):
                start = perf_counter()
                if key==2:
                    ids,degree = polynomial_page(graph,seed,time)
                    timing['polynomial'].append((perf_counter()-start)*1000)
                    baselines.append(degree)
                    np.testing.assert_array_equal(np.sort(ids),target)
                    continue
                steps = 4*int(key)
                ids,gap,bound,scores = spectral_page(lap,seed,time,eig,basis,lower,coupling,steps)
                hit = gap>np.sqrt(2)*bound
                if not hit:
                    ids,_ = polynomial_page(graph,seed,time)
                timing[steps].append((perf_counter()-start)*1000)
                accepted[steps].append((hit,gap,bound))
                assert np.linalg.norm(scores-reference)<=bound+1e-10
                np.testing.assert_array_equal(np.sort(ids),target)
        print(name,count,'polynomial baseline median ms and steps',
              round(float(np.median(timing['polynomial'])),4),float(np.median(baselines)),flush=True)
        for steps,records in accepted.items():
            flag,gap,bound = np.array(records).T
            modes = np.asarray(timing[steps])
            nz = flag.astype(bool)
            print(name,count,steps,'pass',int(flag.sum()),'of',len(flag),
                  'median gap',f'{np.median(gap):.4g}','median bound',f'{np.median(bound):.4g}',
                  'end-to-end median/mean/p95 ms',
                  np.round([np.median(modes),np.mean(modes),np.quantile(modes,.95)],4).tolist(),
                  'passes / fallback median ms',
                  [round(float(np.median(modes[mask])),4) if mask.any() else None
                   for mask in (nz,~nz)],'wrong accepted or fallback 0',flush=True)


def row_norms(lap,basis,cut,coupling,steps):
    """Bound each image's sensitivity to the unresolved part of the heat kernel."""
    n = lap.shape[0]
    gamma = 1.+cut/2
    euler = gamma*sparse.eye(n,format='csr')-.5*lap
    result = np.empty(n)
    for start in range(0,n,128):
        stop = min(start+128,n)
        indices = np.arange(start,stop)
        residual = np.ascontiguousarray(-(basis@basis[start:stop].T))
        residual[indices,indices-start] += 1
        for _ in range(steps):
            residual = euler@residual
        result[start:stop] = np.linalg.norm(residual,axis=0)
    # The true block-diagonal operator and the computed Euler polynomial differ by this bound.
    return result+.5*steps*gamma**(steps-1)*coupling


def verify_row_certificate(name):
    graph,lap,_,sources,_,_ = world(name)
    time,count,steps = 64.,192,32
    start = perf_counter()
    eigen,u,_ = slow_modes(lap,count+1)
    setup_ms = (perf_counter()-start)*1000
    eig,basis,coupling,cut,inertia_ms,min_pivot = spectral_floor(lap,eigen,u,count)
    start = perf_counter()
    assert steps*np.log(2/cut)<=time*(2-cut)
    sensitivity = np.exp(-time*cut)*row_norms(lap,basis,cut,coupling,steps)
    cache_ms = (perf_counter()-start)*1000
    reference = Chebyshev(graph,(time,),5e-13)
    discount = np.exp(-time*eig)
    print(name,'row-bound offline basis/LDL/row norms ms',
          np.round([setup_ms,inertia_ms,cache_ms],3).tolist(),'min pivot',f'{min_pivot:.3g}',
          'basis MiB',round(basis.nbytes/2**20,3),'row norms KiB',round(sensitivity.nbytes/1024,2),
          'certificate attenuation min/median/max',
          np.round(np.quantile(sensitivity*np.exp(time*cut),[0,.5,1]),5).tolist(),flush=True)
    rng = np.random.default_rng(112)
    runs = {'poly':[],'global':[],'global-cached-max':[],'row':[]}
    accepted = {key:0 for key in runs if key!='poly'}
    sensitivity_max = float(sensitivity.max())
    polynomial_weights(time)
    for seed in sources:
        values = reference.apply(seed)[:,0]
        target = np.sort(np.argsort(-values,kind='stable')[:K])
        for method in rng.permutation(list(runs)):
            start = perf_counter()
            if method=='poly':
                ids,_ = polynomial_page(graph,seed,time)
                bound = None
            else:
                support = np.flatnonzero(seed)
                coeff = basis[support].T@seed[support]
                score = basis@(discount*coeff)
                ids,gap = boundary(score)
                norm = np.linalg.norm(seed)
                complement = np.sqrt(max(0.,norm**2-coeff@coeff))
                slack = time*coupling*norm+ROUNDING_SLACK
                if method=='row':
                    bound = sensitivity*complement+slack
                    outside = score+bound
                    outside[ids] = -np.inf
                    passed = (score[ids]-bound[ids]).min()>outside.max()
                elif method=='global-cached-max':
                    bound = sensitivity_max*complement+slack
                    passed = gap>2*bound
                else:
                    bound = np.exp(-time*cut)*complement+slack
                    passed = gap > np.sqrt(2)*bound
                if passed:
                    accepted[method] += 1
                else:
                    ids,_ = polynomial_page(graph,seed,time)
            runs[method].append((perf_counter()-start)*1000)
            if bound is not None:
                assert np.all(np.abs(score-values)<=bound+1e-10)
            np.testing.assert_array_equal(np.sort(ids),target)
    offline = setup_ms+cache_ms+inertia_ms
    for key,ms in runs.items():
        print(name,key,'accepted',accepted.get(key), 'total',len(ms), 'wrong',0,
              'online median / mean / p95 ms',
              np.round([np.median(ms),np.mean(ms),np.quantile(ms,.95)],4).tolist(),flush=True)
    improvement = np.mean(runs['poly'])-np.mean(runs['row'])
    print(name,'row-bound break-even queries',
          int(np.ceil(offline/improvement)) if improvement>0 else None,flush=True)


def cache_sensitivity(name):
    """Count actual cache-only substitution errors under three standard seed budgets."""
    graph,lap,sim,_,_,_ = world(name)
    eigen,basis,_ = slow_modes(lap,192)
    times = (16.,64.)
    exact_heat = Chebyshev(graph,times,5e-13)
    for seed_count in (5,10,20):
        near = np.argpartition(-sim,seed_count-1,axis=0)[:seed_count]
        mismatch = np.zeros((2,len(times)),dtype=int)
        for j,ids in enumerate(near.T):
            query = np.zeros(lap.shape[0])
            query[ids] = np.maximum(sim[ids,j],0).astype('d')**3
            exact = exact_heat.apply(query)
            for ri,size in enumerate((96,192)):
                low = basis[:,:size]@((basis[ids,:size].T@query[ids])[:,None]*
                                      np.exp(-np.outer(eigen[:size],times)))
                a = np.sort(np.argpartition(-exact,K-1,axis=0)[:K],axis=0)
                b = np.sort(np.argpartition(-low,K-1,axis=0)[:K],axis=0)
                mismatch[ri] += (a!=b).any(0)
        print(name,'seed count',seed_count,'queries with changed top-ten set',
              'rows r=96/192 and columns t=16/64',mismatch.tolist(),flush=True)


def main():
    parser = ArgumentParser()
    parser.add_argument('experiment',choices=('route','certificate','row-bound','cache-sensitivity'))
    args = parser.parse_args()
    if args.experiment=='route':
        cases = {name:routing_data(name) for name in DATASETS}
        for name,other in (DATASETS,DATASETS[::-1]):
            routing_report(name,cases[name],cases[other])
    elif args.experiment=='certificate':
        for name in DATASETS:
            verify_spectral(name)
    elif args.experiment=='row-bound':
        for name in DATASETS:
            verify_row_certificate(name)
    else:
        for name in DATASETS:
            cache_sensitivity(name)


if __name__=='__main__':
    main()
