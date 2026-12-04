"""Test task-level effects of shift-invert with public RevisitOP GeM descriptors."""
from argparse import ArgumentParser
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from graph_numerics import Chebyshev, Krylov
from scipy import sparse
from scipy.io import loadmat
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg, eigsh, expm_multiply, splu

ROOT = Path(__file__).resolve().parent
DATASETS = ('roxford5k','rparis6k')
SCALES = (4.,16.,64.,256.)
EXPECTED = {'roxford5k':(64.67,38.47),'rparis6k':(77.20,56.32)}
NEIGHBORS = 30
QUERY_SEEDS = 10
MODES = 96


def normalized_graph(descriptors,neighbors=NEIGHBORS):
    count = len(descriptors)
    tails,weights = [],[]
    for start in range(0,count,128):
        stop = min(start+128,count)
        sim = descriptors[start:stop]@descriptors.T
        sim[np.arange(stop-start),np.arange(start,stop)] = -np.inf
        choices = np.argpartition(-sim,neighbors-1,axis=1)[:,:neighbors]
        tails.append(choices.ravel())
        weights.append(np.maximum(np.take_along_axis(sim,choices,axis=1),0).ravel()**3)
    directed = sparse.csr_matrix((np.concatenate(weights).astype('d'),
                                  (np.repeat(np.arange(count),neighbors),np.concatenate(tails))),
                                 shape=(count,count))
    adjacency = directed.minimum(directed.T)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    scale = sparse.diags(1/np.sqrt(np.where(degree>0,degree,1.)),format='csr')
    normalized = (scale@adjacency@scale).tocsr()
    return normalized,degree


def read_case(name):
    data = Path(os.environ.get('SPECTRAL_REVISIT_DATA', ROOT/'.graph_revisitop'))
    features = loadmat(data/f'{name}_resnet_rsfm120k_gem.verified.mat',
                       variable_names=('X','Q'),verify_compressed_data_integrity=True)
    metadata = loadmat(data/f'gnd_{name}.verified.mat',simplify_cells=True,verify_compressed_data_integrity=True)
    index,query = (np.ascontiguousarray(features[key].T,dtype='f') for key in ('X','Q'))
    nodes = len(index)
    assert nodes==len(metadata['imlist']) and len(query)==len(metadata['gnd'])==70
    relevance = np.zeros((len(query),nodes),dtype=np.int8)
    for row,gold in zip(relevance,metadata['gnd']):
        for cls,value in (('easy',1),('hard',2),('junk',-1)):
            ids = np.asarray(gold[cls],dtype=int).ravel()-1
            assert np.all((ids>=0)&(ids<nodes)) and not np.any(row[ids])
            row[ids] = value
    return index,query,relevance


def metrics(rank, relevance):
    ranked = relevance[rank]
    rows = []
    for hard in (False,True):
        filtered = ranked[ranked>=0]
        if hard:
            filtered = filtered[filtered!=1]
        hits = np.flatnonzero(filtered>0)
        if not len(hits):
            rows.append((np.nan,np.nan))
            continue
        j = np.arange(len(hits))
        upper = (j+1)/(hits+1)
        lower = np.divide(j,hits,out=np.ones(len(hits)),where=hits>0)
        rows.append((float(np.mean((upper+lower)/2)),float(np.sum(hits<10)/10)))
    return rows


def ranking(values, labels):
    order = np.argsort(-values,axis=0,kind='stable')
    stats = np.array([metrics(order[:,j],label) for j,label in enumerate(labels)])
    # Compare actual visible first-page results, including distractors.
    return stats,order[:10].T


def summary(name,stats):
    mean = np.nanmean(stats,axis=0)
    print(name,'mAP medium/hard',np.round(100*mean[:,0],3).tolist(),
          'P@10 medium/hard',np.round(100*mean[:,1],3).tolist(),flush=True)
    return mean


def query_seeds(index,queries):
    timings,similarities,sources = [],[],[]
    for query in queries:
        start = perf_counter()
        sim = index@query
        seed = np.zeros(len(index))
        near = np.argpartition(-sim,QUERY_SEEDS-1)[:QUERY_SEEDS]
        seed[near] = np.maximum(sim[near],0).astype('d')**3
        timings.append(1000*(perf_counter()-start))
        similarities.append(sim)
        sources.append(seed)
    return np.array(similarities).T,np.array(sources),np.median(timings)


def slow_modes(lap,count=MODES):
    n = lap.shape[0]
    factor = splu((lap+.03*sparse.eye(n,format='csr')).tocsc(),permc_spec='MMD_AT_PLUS_A')
    inv = LinearOperator(lap.shape,matvec=factor.solve,dtype=np.float64)
    values,basis = eigsh(lap,k=count,sigma=-.03,OPinv=inv,v0=np.random.default_rng(577).normal(size=n),
                         tol=1e-10)
    residual = np.linalg.norm(lap@basis-basis*values,axis=0).max()
    np.testing.assert_allclose(basis.T@basis,np.eye(count),rtol=0,atol=2e-9)
    assert residual < 1e-7
    return np.maximum(values,0),basis,residual


def task_diff(candidate, control):
    diff = candidate[:,1,0]-control[:,1,0]
    return [int(np.sum(diff>1e-8)),int(np.sum(diff < -1e-8))]


def case(name):
    index,queries,labels = read_case(name)
    sim,source,query_ms = query_seeds(index,queries)
    cosine,_ = ranking(sim,labels)
    stats = summary(f'{name} cosine',cosine)
    np.testing.assert_allclose(100*stats[:,0],EXPECTED[name],rtol=0,atol=.045)
    start = perf_counter()
    graph,degree = normalized_graph(index)
    lap = sparse.eye(len(index),format='csr')-graph
    print(name,'images',len(index),'queries',len(queries),'nnz',graph.nnz,
          'isolates',int(np.count_nonzero(degree==0)),
          'components',connected_components(graph,return_labels=False),
          'build ms',round(1000*(perf_counter()-start),3),'query cosine and seed median ms',
          round(float(query_ms),4),flush=True)
    return graph,lap,source,labels,cosine


def references(name,world):
    graph,lap,source,labels,cosine = world
    heat = Chebyshev(graph,SCALES,5e-13)
    exact = np.stack([heat.apply(seed) for seed in source],axis=1)
    for j,scale in enumerate(SCALES):
        answer = expm_multiply(-scale*lap,source[0],traceA=-scale*lap.diagonal().sum())
        np.testing.assert_allclose(exact[:,0,j],answer,rtol=2e-9,atol=4e-13)

    for alpha in (.9,.99):
        shifted = sparse.eye(lap.shape[0],format='csr')-alpha*graph
        rows,clock = [],[]
        for seed in source:
            start = perf_counter()
            out,info = cg(shifted,seed,rtol=1e-8)
            clock.append(1000*(perf_counter()-start))
            assert info==0
            rows.append(out)
        stats,_ = ranking(np.column_stack(rows),labels)
        summary(f'{name} resolvent CG alpha={alpha} online {np.median(clock):.3f} ms',stats)

    start = perf_counter()
    eigen,basis,residual = slow_modes(lap)
    print(name,'eigen setup ms',round(1000*(perf_counter()-start),2),
          'smallest values',np.round(eigen[:6],8).tolist(),'largest cached',round(eigen[-1],6),
          'max spectral residual',f'{residual:.2g}',flush=True)
    refs = []
    for j,scale in enumerate(SCALES):
        stats,top = ranking(exact[:,:,j],labels)
        summary(f'{name} exact heat t={scale:g}',stats)
        base = np.nanmean(stats[:,1,0]-cosine[:,1,0])
        print(name,'t',scale,'hard AP vs cosine pp',round(100*base,3),
              'up/down',task_diff(stats,cosine),flush=True)
        # Count the stationary modes too, then remove them in a separate control.
        mask = eigen<=1/scale
        positive = mask & (eigen>1e-8)
        slow = basis[:,mask]
        no_stationary = basis[:,positive]
        content = exact[:,:,j]
        total = np.linalg.norm(content,axis=0)
        removed = content-slow@(slow.T@content)
        removed_positive = content-no_stationary@(no_stationary.T@content)
        ablated,_ = ranking(removed,labels)
        ablated_positive,_ = ranking(removed_positive,labels)
        print(name,'slow',scale,'modes below 1/t',int(mask.sum()),'positive',int(positive.sum()),
              'complete',bool(eigen[-1]>1/scale),'median L2 share removing all',
              round(float(np.median(np.linalg.norm(content-removed,axis=0)/total)),4),
              'hard mAP exact and ablated/all/positive',
              np.round(100*np.array([np.nanmean(x[:,1,0]) for x in (stats,ablated,ablated_positive)]),3).tolist(),
              'positive-only removal changes hard AP up/down',task_diff(ablated_positive,stats),flush=True)
        refs.append((stats,top))
    return exact,refs


def make_solver(option,world,scale):
    graph,lap,_,_,_ = world
    kind,depth,arg = option
    if kind=='cheb':
        return Chebyshev(graph,(scale,),arg)
    return Krylov(lap,(scale,),depth,arg)


def benchmark(name,world,exact,refs,policies):
    _,_,sources,labels,_ = world
    options = {
        'cheb': [('cheb',0,err) for err in (1e-2,1e-4,1e-7)],
        'ordinary': [('ordinary',depth,None) for depth in (4,8,16,32,64)],
        'shift': [('shift',depth,sigma) for depth in (4,8,16) for sigma in (.03,.12)],
    }
    rng = np.random.default_rng(201)
    for j,scale in enumerate(SCALES):
        truth,first_page = refs[j]
        under_test = ([key for group in options.values() for key in group]
                      if policies is None else policies[scale])
        perf = {}
        for oi in rng.permutation(len(under_test)):
            option = under_test[oi]
            start = perf_counter()
            engine = make_solver(option,world,scale)
            setup_ms = 1000*(perf_counter()-start)
            _ = engine.apply(sources[0])
            durations,outputs = [],[]
            for seed in sources:
                start = perf_counter()
                out = engine.apply(seed)[:,0]
                durations.append(1000*(perf_counter()-start))
                outputs.append(out)
            values = np.column_stack(outputs)
            stats,top = ranking(values,labels)
            overlap = np.array([np.intersect1d(a,b).size/len(a) for a,b in zip(first_page,top)])
            error = np.linalg.norm(values-exact[:,:,j],axis=0)/np.linalg.norm(exact[:,:,j],axis=0)
            m_ap = np.nanmean(stats[:,1,0])*100
            p_at_10 = np.nanmean(stats[:,1,1])*100
            med = float(np.median(durations))
            deviation = np.nanmean(np.abs(stats[:,1,0]-truth[:,1,0]))*100
            heat_ap = np.nanmean(truth[:,1,0])*100
            perf[option] = (med,abs(m_ap-heat_ap),float(overlap.mean()))
            print(name,'bench',scale,option,'online/setup/70 total ms',
                  np.round([med,setup_ms,setup_ms+sum(durations)],4).tolist(),
                  'hard mAP/P10/mean abs AP change',np.round([m_ap,p_at_10,deviation],4).tolist(),
                  'top10 overlap',round(float(overlap.mean()),5),
                  'different first page queries',int(np.sum(overlap<1)),
                  'hard AP improves/worsens versus exact heat',task_diff(stats,truth),
                  'p95 relative error',f'{np.quantile(error,.95):.4g}',flush=True)
        if policies is None:
            yield scale,[pick_candidate(group,perf) for group in options.values()]
        else:
            print(name,'frozen policy',scale,under_test,flush=True)


def pick_candidate(group,perf):
    eligible = [option for option in group if perf[option][1]<=.2 and perf[option][2]>=.98]
    winner = (min(eligible,key=lambda option:perf[option][0]) if eligible else
              min(group,key=lambda option:(-perf[option][2],perf[option][1],perf[option][0])))
    print('Oxford selection',winner,'passed',bool(eligible),flush=True)
    return winner


def shared_spectral_audit(name,world):
    """Reuse an offline shift-invert basis to test amortized rankings."""
    graph,lap,sources,labels,_ = world
    sizes = (32,96,192)
    scales = (16.,64.,256.)
    reference = Chebyshev(graph,scales,5e-13)
    exact = np.stack([reference.apply(seed) for seed in sources],axis=1)
    gen = np.random.default_rng(423)
    for count in sizes:
        start = perf_counter()
        eigen,basis,_ = slow_modes(lap,count)
        offline = 1000*(perf_counter()-start)
        # The query seeds have only ten nonzeros. Gather the corresponding basis rows.
        print(name,'shared',count,'offline ms',round(offline,3),
              'basis MiB',round(basis.nbytes/2**20,3),
              'last retained eigenvalue',round(eigen[-1],6),flush=True)
        for j,scale in enumerate(scales):
            truth,first_page = ranking(exact[:,:,j],labels)
            poly = Chebyshev(graph,(scale,),1e-4)
            discount = np.exp(-scale*eigen)
            rows = dict(spectral=[],cheb=[])
            clocks = dict(spectral=[],cheb=[])
            for seed in sources:
                for method in gen.permutation(('spectral','cheb')):
                    start = perf_counter()
                    if method=='spectral':
                        support = np.flatnonzero(seed)
                        coeff = basis[support].T@seed[support]
                        output = basis@(discount*coeff)
                    else:
                        output = poly.apply(seed)[:,0]
                    order = np.argsort(-output,kind='stable')
                    clocks[method].append(1000*(perf_counter()-start))
                    rows[method].append(order)
            spec = np.median(clocks['spectral'])
            poly_ms = np.median(clocks['cheb'])
            for method in rows:
                ranks = rows[method]
                stats = np.array([metrics(rank,rel) for rank,rel in zip(ranks,labels)])
                common = np.array([np.intersect1d(rank[:10],page).size/10
                                   for rank,page in zip(ranks,first_page)])
                print(name,'shared-bench',count,scale,method,'solve and sort median ms',
                      round(spec if method=='spectral' else poly_ms,4),
                      'hard mAP',round(float(100*np.nanmean(stats[:,1,0])),4),
                      'mean abs AP deviation pp',
                      round(float(100*np.nanmean(np.abs(stats[:,1,0]-truth[:,1,0]))),4),
                      'top10 overlap',round(float(common.mean()),5),
                      'break-even queries estimate',int(np.ceil(offline/(poly_ms-spec)))
                      if method=='spectral' and poly_ms>spec else None,flush=True)


def main():
    parser = ArgumentParser()
    parser.add_argument('--references-only',action='store_true')
    parser.add_argument('--shared-spectral',action='store_true')
    args = parser.parse_args()
    policy = None
    for name in DATASETS:
        world = case(name)
        if args.shared_spectral:
            shared_spectral_audit(name,world)
            continue
        exact,ref = references(name,world)
        if not args.references_only:
            frozen = dict(benchmark(name,world,exact,ref,policy))
            if policy is None:
                policy = frozen


if __name__=='__main__':
    main()
