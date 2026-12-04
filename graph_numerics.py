"""Sparse approximations to graph heat diffusion."""
import numpy as np
from scipy import sparse
from scipy.linalg import eigh_tridiagonal
from scipy.sparse.linalg import splu
from scipy.special import ive


class Chebyshev:
    def __init__(self, normalized, scales, tolerance):
        self.operator = normalized
        k = np.arange(512)[:,None]
        coeff = ive(k,np.array(scales)[None,:])
        coeff[1:] *= 2
        good = np.flatnonzero(np.all(1-np.cumsum(coeff,axis=0)<=tolerance,axis=1))
        if not len(good):
            raise ValueError('Increase the Chebyshev coefficient budget')
        self.coeff = coeff[:good[0]+1]

    def apply(self, seed):
        depth = len(self.coeff)
        basis = np.empty((depth,len(seed)))
        basis[0] = seed
        if depth > 1:
            basis[1] = self.operator@seed
        for j in range(2,depth):
            basis[j] = 2*(self.operator@basis[j-1])-basis[j-2]
        return basis.T@self.coeff


class Krylov:
    def __init__(self, laplacian, scales, depth, shift=None):
        self.lap = laplacian
        self.scales = np.asarray(scales)
        self.depth = depth
        self.shift = shift
        if shift is None:
            self.apply_operator = laplacian.dot
        else:
            factored = splu(laplacian.tocsc()+shift*sparse.eye(laplacian.shape[0],format='csc'),
                            permc_spec='MMD_AT_PLUS_A')
            self.apply_operator = factored.solve

    def apply(self, seed):
        magnitude = np.linalg.norm(seed)
        if magnitude == 0:
            return np.zeros((len(seed),len(self.scales)))
        vectors = np.empty((self.depth,len(seed)))
        vectors[0] = seed/magnitude
        alpha, beta = np.empty(self.depth),np.empty(self.depth-1)
        dim = self.depth
        for j in range(self.depth):
            current = vectors[j]
            remainder = self.apply_operator(current)
            if j:
                remainder -= beta[j-1]*vectors[j-1]
            alpha[j] = remainder@current
            if j+1 == self.depth:
                break
            remainder -= alpha[j]*current
            # Implicit convergence or a zero Krylov direction.
            beta[j] = np.linalg.norm(remainder)
            if beta[j] < 1e-13:
                dim = j+1
                break
            vectors[j+1] = remainder/beta[j]
        if dim == 1:
            eig,U = alpha[:1],np.ones((1,1))
        else:
            eig,U = eigh_tridiagonal(alpha[:dim],beta[:dim-1],check_finite=False)
        if self.shift is not None:
            eig = 1/np.maximum(eig,np.finfo(float).tiny)-self.shift
        kernel = np.exp(-np.maximum(eig,0)[:,None]*self.scales[None,:])
        return magnitude*(vectors[:dim].T@(U@(U[0,:,None]*kernel)))
