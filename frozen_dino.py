"""Fixed 112-pixel DINOv2 descriptor inference for the optional SfM experiment."""
import json
import os
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from scipy.special import erf

ROOT = Path(__file__).resolve().parent
SIZE = 112
PATCH = 14
GRID = SIZE // PATCH


def load_weights(path):
    with path.open('rb') as stream:
        size = struct.unpack('<Q',stream.read(8))[0]
        metadata = json.loads(stream.read(size))
    return {name: np.memmap(path,mode='r',dtype='<f4',
                            offset=8+size+spec['data_offsets'][0],shape=tuple(spec['shape']))
            for name,spec in metadata.items() if name!='__metadata__'}


def resize_position(inputs,size,offset=0.):
    """Keys cubic interpolation with edge padding and half-pixel centers."""
    original = len(inputs)
    position = (np.arange(size)+.5)*original/(size+offset)-.5
    idx = np.floor(position).astype(int)[:,None]+np.arange(-1,3)
    delta = np.abs(position[:,None]-idx)
    weight = np.where(delta<=1,1.25*delta**3-2.25*delta**2+1,
                      -.75*delta**3+3.75*delta**2-6*delta+3)
    idx = np.clip(idx,0,original-1)
    tmp = np.einsum('gk,gkwd->gwd',weight,inputs[idx])
    return np.einsum('wk,gwkd->gwd',weight,tmp[:,idx]).astype('f')


def layer_norm(x,w,b):
    centered = x-x.mean(axis=-1,keepdims=True)
    return centered*(1/np.sqrt((centered*centered).mean(axis=-1,keepdims=True)+1e-6))*w+b


class FrozenDino:
    def __init__(self):
        self.weights = load_weights(Path(os.environ.get('SPECTRAL_DINO_WEIGHTS', ROOT/'.graph_sfm'/'model.safetensors')))
        self.qkv = []
        for k in range(12):
            prefix = f'encoder.layer.{k}.attention.attention.'
            w,b = [np.concatenate([self.weights[prefix+n+'.'+suffix]
                                   for n in ('query','key','value')],axis=0)
                   for suffix in ('weight','bias')]
            self.qkv.append((w,b))

    def infer(self,images,offset=0.):
        w = self.weights
        x = np.array(images,dtype='f')/255
        x = (x-np.array([.485,.456,.406],dtype='f'))/np.array([.229,.224,.225],dtype='f')
        n = len(x)
        patches = x.reshape(n,GRID,PATCH,GRID,PATCH,3).transpose(0,1,3,5,2,4)
        patches = patches.reshape(n,GRID*GRID,3*PATCH*PATCH)
        pos = w['embeddings.position_embeddings'][0]
        pos_grid = resize_position(pos[1:].reshape(37,37,384),GRID,offset).reshape(-1,384)
        x = patches@w['embeddings.patch_embeddings.projection.weight'].reshape(384,-1).T
        x += w['embeddings.patch_embeddings.projection.bias']+pos_grid
        cls = np.broadcast_to(w['embeddings.cls_token']+pos[:1],(n,1,384))
        x = np.concatenate((cls,x),axis=1)
        retained = []
        for k,(qw,qb) in enumerate(self.qkv):
            p = f'encoder.layer.{k}.'
            norm = layer_norm(x,w[p+'norm1.weight'],w[p+'norm1.bias'])
            q,kvec,v = np.split(norm@qw.T+qb,3,axis=-1)
            q,kvec,v = (a.reshape(n,GRID*GRID+1,6,64).transpose(0,2,1,3) for a in (q,kvec,v))
            attention = (q@kvec.swapaxes(-2,-1))*.125
            attention -= attention.max(axis=-1,keepdims=True)
            weights = np.exp(attention)
            weights /= weights.sum(axis=-1,keepdims=True)
            a = (weights@v).transpose(0,2,1,3).reshape(n,GRID*GRID+1,384)
            a = a@w[p+'attention.output.dense.weight'].T+w[p+'attention.output.dense.bias']
            x += a*w[p+'layer_scale1.lambda1']
            norm = layer_norm(x,w[p+'norm2.weight'],w[p+'norm2.bias'])
            z = norm@w[p+'mlp.fc1.weight'].T+w[p+'mlp.fc1.bias']
            z *= .5*(1+erf(z*np.float32(np.sqrt(.5))))
            z = z@w[p+'mlp.fc2.weight'].T+w[p+'mlp.fc2.bias']
            x += z*w[p+'layer_scale2.lambda1']
            if k in (5,8,11):
                retained.append(layer_norm(x,w['layernorm.weight'],w['layernorm.bias'])[:,1:])
        return np.concatenate(retained,axis=-1)


def as_image(image):
    return np.array(image.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BICUBIC))
