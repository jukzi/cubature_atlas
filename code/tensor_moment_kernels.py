"""Small cached native tensor-product kernels used by numerical searches.

The basis tables themselves may be real or complex (complex-step solvers
retain their original arithmetic). The dense linear algebra stays in BLAS.
"""
import numpy as np
from atlas_kernels import compiled


def _tensor_rows(P,indices,F):
    for i in range(len(indices)):
        for j in range(P.shape[2]):
            v=P[0,indices[i,0],j]
            for a in range(1,P.shape[0]):
                v*=P[a,indices[i,a],j]
            F[i,j]=v


tensor_rows_fast=compiled(_tensor_rows)


def tensor_rows(P,indices):
    P=np.asarray(P)
    idx=np.asarray(indices,dtype=np.int64).reshape(-1,P.shape[0])
    F=np.empty((len(idx),P.shape[2]),dtype=P.dtype)
    (tensor_rows_fast or _tensor_rows)(P,idx,F)
    return F


def _ball_pair_jac(P,D,indices,w,F,J):
    for i in range(len(indices)):
        a,b,c=indices[i]
        for j in range(P.shape[2]):
            x,y,z=P[0,a,j],P[1,b,j],P[2,c,j]
            v=x*y*z
            F[i,j]=v
            if len(J):
                ww=2*w[j]
                N=len(w)
                J[i,j]=D[0,a,j]*y*z*ww
                J[i,N+j]=x*D[1,b,j]*z*ww
                J[i,2*N+j]=x*y*D[2,c,j]*ww
                J[i,3*N+j]=2*v


ball_pair_fast=compiled(_ball_pair_jac)


def ball_pair(P,D,indices,w,jac=True):
    P=np.asarray(P);D=np.asarray(D)
    idx=np.asarray(indices,dtype=np.int64).reshape(-1,P.shape[0])
    F=np.empty((len(idx),len(w)))
    J=np.empty((len(idx),4*len(w))) if jac else np.empty((0,0))
    (ball_pair_fast or _ball_pair_jac)(P,D,idx,w,F,J)
    return F,J


def _square_orbit_rows(px,dx,py,dy,ii,jj,orbit,cxa,cxb,cya,cyb,K,N,F,J):
    # Accumulate sparse orbit chain rules directly rather than multiplying
    # dense one-hot image matrices.
    for i in range(len(ii)):
        a,b=ii[i],jj[i]
        total=0.
        for j in range(len(orbit)):
            p,q=px[a,j],py[b,j]
            total+=p*q
            gx=dx[a,j]*q
            gy=p*dy[b,j]
            k=orbit[j]
            J[i,k]+=gx*cxa[j]+gy*cya[j]
            J[i,K+k]+=gx*cxb[j]+gy*cyb[j]
        F[i]=total/N
        for k in range(2*K):
            J[i,k]/=N


square_orbits_fast=compiled(_square_orbit_rows)


def square_orbits(px,dx,py,dy,ii,jj,orbit,cxa,cxb,cya,cyb,K,N):
    F=np.empty(len(ii))
    J=np.zeros((len(ii),2*K))
    (square_orbits_fast or _square_orbit_rows)(px,dx,py,dy,ii,jj,orbit,cxa,cxb,cya,cyb,K,N,F,J)
    return F,J


def _tensor_axis(P,D,indices,axis,G):
    for i in range(len(indices)):
        for j in range(P.shape[2]):
            v=D[axis,indices[i,axis],j]
            for a in range(P.shape[0]):
                if a!=axis:
                    v*=P[a,indices[i,a],j]
            G[i,j]=v


tensor_axis_fast=compiled(_tensor_axis)


def tensor_axis(P,D,indices,axis):
    P=np.asarray(P);D=np.asarray(D)
    idx=np.asarray(indices,dtype=np.int64).reshape(-1,P.shape[0])
    G=np.empty((len(idx),P.shape[2]),dtype=P.dtype)
    (tensor_axis_fast or _tensor_axis)(P,D,idx,axis,G)
    return G


def _density_tensor_jac(P,D,indices,Phi,g,dg,chain,A,S,W,J):
    for i in range(len(indices)):
        for j in range(len(g)):
            for ax in range(P.shape[0]):
                v=D[ax,indices[i,ax],j]*chain[j,ax]
                for a in range(P.shape[0]):
                    if a!=ax:
                        v*=P[a,indices[i,a],j]
                J[i,j,ax]=W*((v*g[j]+Phi[i,j]*dg[j,ax])/S-A[i]*dg[j,ax]/(S*S))


density_tensor_fast=compiled(_density_tensor_jac)


def density_tensor_jac(P,D,indices,Phi,g,dg,chain,A,S,W):
    J=np.empty((len(indices),len(g),P.shape[0]))
    (density_tensor_fast or _density_tensor_jac)(P,D,np.asarray(indices,dtype=np.int64).reshape(-1,P.shape[0]),Phi,g,dg,chain,A,S,W,J)
    return J
