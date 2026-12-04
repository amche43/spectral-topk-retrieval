"""Benchmark a real loopback Qdrant server with a fixed graph reranking sidecar."""
from contextlib import contextmanager
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
import zipfile

import numpy as np
import requests

from graph_retrieval_adaptive_audit import (ROUNDING_SLACK, boundary, polynomial_page,
                                            polynomial_weights, row_norms, spectral_floor)
from graph_retrieval_shift_audit import (Chebyshev, DATASETS, normalized_graph, read_case,
                                         slow_modes)
from scipy import sparse

ROOT = Path(__file__).resolve().parent
INSTALL = Path(os.environ.get('SPECTRAL_QDRANT_HOME', ROOT/'.graph_qdrant'))
EXPLICIT_BINARY = os.environ.get('SPECTRAL_QDRANT_BIN')
TIME = 64.
COUNT = 192


def unused_port():
    with socket.socket() as server:
        server.bind(('127.0.0.1',0))
        return server.getsockname()[1]


def request(client,base,method,path,body=None):
    response = client.request(method,base+path,json=body,timeout=20)
    if not response.ok:
        raise RuntimeError(f'Qdrant {method} {path}: {response.status_code} {response.text[:600]}')
    return response.json()


@contextmanager
def qdrant():
    INSTALL.mkdir(parents=True,exist_ok=True)
    executable = (Path(EXPLICIT_BINARY).resolve() if EXPLICIT_BINARY else
                  INSTALL/('qdrant.exe' if os.name=='nt' else 'qdrant'))
    if EXPLICIT_BINARY and not executable.is_file():
        raise FileNotFoundError(executable)
    if not executable.exists():
        if os.name!='nt':
            raise RuntimeError('Set SPECTRAL_QDRANT_BIN to an official Qdrant executable')
        if not (INSTALL/'qdrant.zip').is_file():
            raise FileNotFoundError('Place the official Windows archive in .graph_qdrant/qdrant.zip')
        with zipfile.ZipFile(INSTALL/'qdrant.zip') as archive:
            names = [entry for entry in archive.namelist() if Path(entry).name=='qdrant.exe']
            if len(names)!=1:
                raise ValueError('Expected one qdrant.exe in the official release')
            executable.write_bytes(archive.read(names[0]))
    with TemporaryDirectory(prefix='server-',dir=INSTALL) as data, requests.Session() as client:
        client.trust_env = False
        port = unused_port()
        base = f'http://127.0.0.1:{port}'
        env = dict(os.environ,QDRANT__SERVICE__HOST='127.0.0.1',QDRANT__SERVICE__HTTP_PORT=str(port),
                   QDRANT__SERVICE__GRPC_PORT=str(unused_port()),QDRANT__TELEMETRY_DISABLED='true',
                   QDRANT__LOG_LEVEL='WARN')
        log_file = Path(data)/'server.log'
        with log_file.open('wb') as log:
            process = subprocess.Popen([str(executable)],cwd=data,env=env,stdout=log,stderr=log,
                                       creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                for _ in range(80):
                    if process.poll() is not None:
                        raise RuntimeError(log_file.read_text('utf-8',errors='replace'))
                    try:
                        print('server',request(client,base,'GET','/'),flush=True)
                        break
                    except requests.RequestException:
                        sleep(.25)
                else:
                    raise RuntimeError('Qdrant did not start on loopback')
                yield client,base
            finally:
                process.terminate()
                try:
                    process.wait(10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def make_collection(client,base,name,index):
    path = f'/collections/{name}'
    start = perf_counter()
    request(client,base,'PUT',path,{'vectors':{'size':index.shape[1],'distance':'Cosine'},
                                    'hnsw_config':{'m':16,'ef_construct':100,'full_scan_threshold':10},
                                    'optimizers_config':{'indexing_threshold':1,'default_segment_number':2}})
    for offset in range(0,len(index),96):
        block = index[offset:offset+96]
        request(client,base,'PUT',path+'/points?wait=true',
                {'batch':{'ids':list(range(offset,offset+len(block))),'vectors':block.tolist()}})
    deadline = perf_counter()+75
    while perf_counter()<deadline:
        info = request(client,base,'GET',path)['result']
        if info['status']=='green' and info['indexed_vectors_count']>=.95*len(index):
            break
        sleep(.3)
    else:
        raise RuntimeError(f'HNSW index did not reach expected coverage: {info}')
    print(name,'indexed / total vectors',info['indexed_vectors_count'],info['points_count'],
          'collection load + indexing seconds',round(perf_counter()-start,3),flush=True)
    return path


def result_page(client,base,path,vector,exact=False):
    payload = {'query':vector,'limit':10,'with_payload':False,'with_vector':False,
               'params':{'exact':exact,'hnsw_ef':128}}
    items = request(client,base,'POST',path+'/points/query',payload)['result']['points']
    return [item['id'] for item in items],[item['score'] for item in items]


def seed_from(points,n):
    ids,similarity = points
    seed = np.zeros(n)
    seed[ids] = np.maximum(similarity,0)**3
    return seed


def sidecar(index):
    start = perf_counter()
    graph,_ = normalized_graph(index)
    graph = ((graph+graph.T)*.5).tocsr()
    lap = sparse.eye(len(index),format='csr')-graph
    eigen,u,_ = slow_modes(lap,COUNT+1)
    eig,basis,coupling,cut,_,_ = spectral_floor(lap,eigen,u,COUNT)
    steps = 32
    assert steps*np.log(2/cut)<=TIME*(2-cut)
    sensitivity = np.exp(-TIME*cut)*row_norms(lap,basis,cut,coupling,steps)
    discount = np.exp(-TIME*eig)
    polynomial_weights(TIME)
    print('extra graph and spectral preparation seconds',round(perf_counter()-start,3),flush=True)

    def rerank(seed):
        ids = np.flatnonzero(seed)
        coeff = basis[ids].T@seed[ids]
        scores = basis@(discount*coeff)
        norm = np.linalg.norm(seed)
        complement = np.sqrt(max(0.,norm**2-coeff@coeff))
        bound = sensitivity*complement+TIME*coupling*norm+ROUNDING_SLACK
        top,_ = boundary(scores)
        outside = scores+bound
        outside[top] = -np.inf
        accepted = (scores[top]-bound[top]).min()>outside.max()
        return (top,True) if accepted else (polynomial_page(graph,seed,TIME)[0],False)

    return graph,rerank


def measure(client,base,name):
    index,queries,labels = read_case(name)
    vectors = queries.tolist()
    path = make_collection(client,base,name,index)
    graph,rerank = sidecar(index)
    oracle = Chebyshev(graph,(TIME,),5e-13)
    references,ann_ref,exact_ref = [],[],[]
    for vector in vectors:
        ann = result_page(client,base,path,vector)
        ans = result_page(client,base,path,vector,exact=True)
        score = oracle.apply(seed_from(ann,len(index)))[:,0]
        references.append(set(np.argsort(-score,kind='stable')[:10]))
        ann_ref.append(set(ann[0]))
        exact_ref.append(set(ans[0]))

    names = ('Qdrant HNSW','Qdrant exhaustive','Qdrant + polynomial','Qdrant + row bounds')
    clock = {key:[] for key in names}
    passes = 0
    rng = np.random.default_rng(22619)
    for j in rng.permutation(len(vectors)):
        vector = vectors[j]
        for method in rng.permutation(names):
            start = perf_counter()
            lookup = result_page(client,base,path,vector,exact=method==names[1])
            if method in names[:2]:
                ids = lookup[0]
                expected = ann_ref[j] if method==names[0] else exact_ref[j]
            else:
                expected = references[j]
                seed = seed_from(lookup,len(index))
                if method==names[2]:
                    ids,_ = polynomial_page(graph,seed,TIME)
                else:
                    ids,hit = rerank(seed)
                    passes += int(hit)
            clock[method].append(1000*(perf_counter()-start))
            assert set(ids)==expected, (name,j,method)
    overlap = np.mean([len(a&b)/10 for a,b in zip(ann_ref,exact_ref)])
    print(name,'HNSW vs exact vector mean set overlap',round(float(overlap),6),
          'row-bound early returns',passes,'of',len(vectors),'reranked set mismatches 0',flush=True)
    for method,ms in clock.items():
        subset = ann_ref if method==names[0] else exact_ref if method==names[1] else references
        accuracy = np.mean([(label[list(ids)]>0).mean() for label,ids in zip(labels,subset)])
        print(name,method,'loopback ms p50/mean/p95',
              np.round([np.median(ms),np.mean(ms),np.quantile(ms,.95)],3).tolist(),
              'annotated relevant fraction of raw top 10',round(float(accuracy),5),flush=True)


if __name__=='__main__':
    with qdrant() as (session,base_url):
        for dataset in DATASETS:
            measure(session,base_url,dataset)
