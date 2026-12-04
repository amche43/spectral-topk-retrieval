"""Compare sparse COLMAP reconstructions at matched image-pair budgets."""
from argparse import ArgumentParser
from collections import defaultdict
import os
from contextlib import closing
from pathlib import Path
import io
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image

from graph_numerics import Chebyshev
from graph_retrieval_shift_audit import normalized_graph
from frozen_dino import FrozenDino, as_image

ROOT = Path(__file__).resolve().parent
PHOTO_DIR = Path(os.environ.get('SPECTRAL_SFM_DATA', ROOT/'.graph_sfm'))
SOURCES = ('sceaux','south-building','gerrard-hall')
SCALES = (4.,64.)
sys.path.append(str(ROOT/'.graph_colmap'))
import pycolmap as colmap


def co_visible_members(members,reference):
    registered = {img.name:img for img in reference.images.values() if img.has_pose}
    known = [item for item in members if Path(item).name in registered]
    tracks = []
    for item in known:
        image = registered[Path(item).name]
        tracks.append({p.point3D_id for p in image.points2D if p.has_point3D()})
    count = len(known)
    limit = 16
    assert count>=limit
    overlap = np.zeros((count,count))
    for i,a in enumerate(tracks):
        for j in range(i):
            b = tracks[j]
            if a and b:
                overlap[i,j] = overlap[j,i] = len(a&b)/np.sqrt(len(a)*len(b))
    nearby = np.argsort(-overlap,axis=1,kind='stable')[:,:limit-1]
    combined = np.take_along_axis(overlap,nearby,axis=1).sum(axis=1)
    anchor = int(np.argmax(combined))
    assert not np.any(nearby[anchor]==anchor)
    selected = sorted([known[anchor],*(known[i] for i in nearby[anchor])])
    print('overlap control anchor',Path(known[anchor]).name,'views',len(selected),
          'min relative co-visibility',round(float(overlap[anchor,nearby[anchor]].min()),3),flush=True)
    return selected


def prepare_images(name,destination,overlap_control):
    destination.mkdir()
    reference_folder = destination.parent/'reference'
    reference_folder.mkdir()
    thumbnails = []
    paths = []
    with ZipFile(PHOTO_DIR/f'{name}.zip') as archive:
        members = sorted(x for x in archive.namelist() if '/images/' in x and x.lower().endswith('.jpg'))
        for member in archive.namelist():
            if '/sparse/' in member and Path(member).name in {
                'cameras.txt','images.txt','points3D.txt','frames.txt','rigs.txt'
            }:
                (reference_folder/Path(member).name).write_bytes(archive.read(member))
        reference = (colmap.Reconstruction(str(reference_folder))
                     if (reference_folder/'cameras.txt').exists() else None)
        if overlap_control:
            assert reference is not None
            subset = co_visible_members(members,reference)
        else:
            ids = np.linspace(0,len(members)-1,min(36,len(members)),dtype=int)
            subset = [members[i] for i in ids]
        for member in subset:
            encoded = archive.read(member)
            path = destination/Path(member).name
            path.write_bytes(encoded)
            with Image.open(io.BytesIO(encoded)) as image:
                thumbnails.append(as_image(image))
            paths.append(path.name)
    return paths,np.stack(thumbnails),len(members),reference


def normalize_output(model,batch,offset):
    features = []
    for i in range(0,len(batch),6):
        tokens = model.infer(batch[i:i+6],offset)[...,-384:]
        features.append(tokens.mean(axis=1))
    pooled = np.ascontiguousarray(np.concatenate(features),dtype='f')
    return pooled/np.linalg.norm(pooled,axis=1,keepdims=True)


def ordered_pairs(scores):
    scores = scores.copy()
    np.fill_diagonal(scores,-np.inf)
    ranks = np.argsort(np.argsort(-scores,axis=1,kind='stable'),axis=1)
    n = len(scores)
    pairs = np.array(np.triu_indices(n,1)).T
    a,b = pairs.T
    smaller = np.minimum(ranks[a,b],ranks[b,a])
    larger = np.maximum(ranks[a,b],ranks[b,a])
    strength = np.maximum(scores[a,b],scores[b,a])
    return pairs[np.lexsort((-strength,larger,smaller))]


def pair_orders(descriptors):
    similarities = descriptors@descriptors.T
    np.fill_diagonal(similarities,-np.inf)
    graph,_ = normalized_graph(descriptors,neighbors=min(8,len(descriptors)-1))
    actual = Chebyshev(graph,SCALES,5e-13)
    p = min(5,graph.shape[0]-1)
    estimates = []
    for row in similarities:
        ids = np.argpartition(-row,p-1)[:p]
        y = np.zeros(len(row))
        y[ids] = np.maximum(row[ids],0)**3
        score = actual.apply(y)
        estimates.append((score/np.maximum(score.max(axis=0),1e-16)).T)
    diffusion = np.stack(estimates,axis=1)
    return {'cosine':ordered_pairs(similarities),'heat4':ordered_pairs(diffusion[0]),
            'heat64':ordered_pairs(diffusion[1])}


def matches(database,images):
    start = perf_counter()
    opts = colmap.FeatureExtractionOptions()
    opts.max_image_size = 1600
    opts.num_threads = 4
    opts.sift.max_num_features = 4096
    colmap.extract_features(str(database),str(images),extraction_options=opts,device=colmap.Device.cpu)
    extract_seconds = perf_counter()-start
    start = perf_counter()
    opts_match = colmap.FeatureMatchingOptions()
    opts_match.num_threads = 4
    colmap.set_random_seed(178)
    colmap.match_exhaustive(str(database),matching_options=opts_match,device=colmap.Device.cpu)
    print('shared CPU extraction/exhaustive matching seconds',
          np.round([extract_seconds,perf_counter()-start],3).tolist(),flush=True)
    with closing(sqlite3.connect(database)) as connection:
        image_ids = dict(connection.execute('SELECT name,image_id FROM images'))
        inliers = dict(connection.execute('SELECT pair_id,rows FROM two_view_geometries'))
    return image_ids,inliers


def align_error(model,reference):
    if reference is None or model is None:
        return None
    def centers(project):
        return {img.name:np.asarray(img.projection_center()).reshape(3)
                for img in project.images.values() if img.has_pose}
    ours,gold = centers(model),centers(reference)
    shared = sorted(ours.keys()&gold.keys())
    if len(shared)<3:
        return None
    a,b = (np.array([item[key] for key in shared]) for item in (ours,gold))
    ref_extent = np.linalg.norm(np.ptp(b,axis=0))
    a,b = a-a.mean(0),b-b.mean(0)
    u,d,v = np.linalg.svd(a.T@b)
    s = np.eye(3)
    s[-1,-1] = np.sign(np.linalg.det(u@v))
    rotated = a@u@s@v
    pred = rotated*(d@np.diag(s)/np.sum(a**2))
    error = np.linalg.norm(pred-b,axis=1)/ref_extent
    return [len(shared),round(float(100*np.median(error)),4),
            round(float(100*np.quantile(error,.9)),4)]


def reconstruct(cached_database,directory,images,selected,reference):
    directory.mkdir()
    database = directory/'mapping.db'
    shutil.copyfile(cached_database,database)
    if selected is not None:
        with closing(sqlite3.connect(database)) as connection, connection:
            for table in ('matches','two_view_geometries'):
                pair_ids = [row[0] for row in connection.execute(f'SELECT pair_id FROM {table}')]
                connection.executemany(f'DELETE FROM {table} WHERE pair_id=?',
                                       [(i,) for i in pair_ids if i not in selected])
    opts = colmap.IncrementalPipelineOptions()
    opts.num_threads = 4
    opts.min_model_size = 3
    opts.max_num_models = 8
    start = perf_counter()
    colmap.set_random_seed(626)
    output = directory/'sparse'
    output.mkdir()
    models = colmap.incremental_mapping(str(database),str(images),str(output),opts)
    runtime = perf_counter()-start
    if not models:
        return 0,0,None,0,runtime,None
    model = max(models.values(),key=lambda m:(m.num_reg_images(),m.num_points3D()))
    return (model.num_reg_images(),model.num_points3D(),model.compute_mean_reprojection_error(),
            len(models),runtime,align_error(model,reference))


def pair_id(a,b):
    return colmap.image_pair_to_pair_id(int(a),int(b))


def evaluate(name,model,offset,aggregates,overlap_control):
    with TemporaryDirectory(prefix=f'{name}-',dir=PHOTO_DIR) as loc:
        root = Path(loc)
        photos = root/'images'
        filenames,data,available,reference = prepare_images(name,photos,overlap_control)
        descriptors = normalize_output(model,data,offset)
        order = pair_orders(descriptors)
        n = len(data)
        print('scene',name,'sample / available images',n,available,flush=True)
        master = root/'features.db'
        identifiers,inliers = matches(master,photos)
        ids = np.array([identifiers[key] for key in filenames])
        budgets = (n,2*n,min(4*n,n*(n-1)//2))
        minimum = int(np.ceil(.90*n))
        for budget in (*budgets,None):
            for method in (order if budget is not None else ('exhaustive',)):
                selected = ({pair_id(ids[i],ids[j]) for i,j in order[method][:budget]}
                            if budget is not None else None)
                # COLMAP verified two-view pairs above the mapper's default minimum.
                usable = sum(value>=15 for key,value in inliers.items()
                             if selected is None or key in selected)
                directory = root/f'{method}-{budget}'
                reg,points,pixels,models,sec,poses = reconstruct(master,directory,photos,selected,reference)
                success = reg>=minimum and points>=100 and pixels is not None and pixels<=2
                print(name,method,'pairs',len(selected) if selected is not None else n*(n-1)//2,
                      'verified',usable,'registered',reg,'of',n,'points',points,
                      'mean reprojection px',round(pixels,4) if pixels is not None else None,
                      'models',models,'mapping seconds',round(sec,3),'pass',success,
                      'official pose overlap and centre error pct median/p90',poses,flush=True)
                if budget is not None:
                    aggregates[method].append((success,reg/n))


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--overlap-control',action='store_true')
    args = parser.parse_args()
    colmap.logging.minloglevel = colmap.logging.Level.ERROR
    print('pycolmap',colmap.__version__,flush=True)
    encoder = FrozenDino()
    phase = 0.0  # Interpolation setting used by the archived experiments.
    totals = defaultdict(list)
    for scene in (SOURCES[1:] if args.overlap_control else SOURCES):
        evaluate(scene,encoder,phase,totals,args.overlap_control)
    for method,rows in totals.items():
        print('AGGREGATE',method,'successful scene/budget combinations',sum(s for s,_ in rows),
              'of',len(rows),'average registered fraction',round(float(np.mean([q for _,q in rows])),4),
              flush=True)
