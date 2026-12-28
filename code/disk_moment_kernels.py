"""Numba scalar Zernike recurrences and batched disk orbit equations."""
import math
import numpy as np
from atlas_kernels import compiled


def _radial(l,m,r):
    q=(l-m)//2
    x=2*r*r-1
    # Jacobi P_q^(0,m)(x), analytic derivative with respect to x.
    p0=1.;d0=0.
    p1=1.;d1=0.
    if q:
        p1=(-m+(m+2)*x)/2
        d1=(m+2)/2
        for k in range(2,q+1):
            t=2*k+m
            den=2*k*(k+m)*(t-2)
            coef=(t-1)*(t*(t-2)*x-m*m)
            dc=(t-1)*t*(t-2)
            back=2*(k-1)*(k+m-1)*t
            p2=(coef*p1-back*p0)/den
            d2=(dc*p1+coef*d1-back*d0)/den
            p0,p1=p1,p2
            d0,d1=d1,d2
    rm=r**m
    v=rm*p1
    d=(m*r**(m-1)*p1 if m else 0.)+4*r*rm*d1
    return v,d


radial_fast=compiled(_radial)
_radial_impl=radial_fast or _radial


def _orbit_rows(rows,k,c,a,b,f,values,J):
    for i in range(len(rows)):
        l,m=rows[i]
        total=0.
        off=0
        z=(-1.)**(l//2) if m==0 else 0.
        for j in range(len(c)):
            total+=c[j]*z
            if len(J):
                J[i,j]=z
        off+=len(c)
        for group,tag in ((a,0),(b,1)):
            sign=(-1.)**(m//k) if tag else 1.
            for j in range(len(group)):
                w,r=group[j,0],group[j,1]
                v,d=_radial_impl(l,m,r)
                coeff=k*sign
                total+=coeff*w*v
                if len(J):
                    J[i,off+2*j]=coeff*v
                    J[i,off+2*j+1]=coeff*w*d
            off+=2*len(group)
        for j in range(len(f)):
            w,r,th=f[j,0],f[j,1],f[j,2]
            v,d=_radial_impl(l,m,r)
            co=math.cos(m*th);si=math.sin(m*th)
            total+=2*k*w*v*co
            if len(J):
                J[i,off+3*j]=2*k*v*co
                J[i,off+3*j+1]=2*k*w*d*co
                J[i,off+3*j+2]=-2*k*w*v*m*si
        values[i]=total-(math.pi if l==0 else 0.)


orbit_rows_fast=compiled(_orbit_rows)


def orbit_rows(rows,k,c,a,b,f,jacobian=True):
    values=np.empty(len(rows))
    J=np.zeros((len(rows),len(c)+2*(len(a)+len(b))+3*len(f))) if jacobian else np.empty((0,0))
    kernel=orbit_rows_fast or _orbit_rows
    kernel(np.asarray(rows,dtype=np.int64),k,c,a,b,f,values,J)
    return values,J


def _ring_rows(rows,k,c,kinds,u,F,J):
    for i in range(len(rows)):
        l,m=rows[i]
        z=(-1.)**(l//2) if m==0 else 0.
        total=0.
        if c:
            total=u[0]*z
            J[i,0]=z
        for j in range(len(kinds)):
            w,r=u[c+2*j],u[c+2*j+1]
            v,d=_radial_impl(l,m,r)
            sign=(-1.)**(m//k) if kinds[j] else 1.
            total+=k*w*v*sign
            J[i,c+2*j]=k*v*sign
            J[i,c+2*j+1]=k*w*d*sign
        F[i]=total-(math.pi if l==0 else 0.)


ring_rows_fast=compiled(_ring_rows)


def ring_rows(rows,k,c,kinds,u):
    F=np.empty(len(rows))
    J=np.zeros((len(rows),len(u)))
    (ring_rows_fast or _ring_rows)(np.asarray(rows,dtype=np.int64),k,c,np.asarray(kinds,dtype=np.int64),u,F,J)
    return F,J


def _equal_rows(rows,p,values,J):
    N=len(p)//2
    im=len(rows)
    for i in range(len(rows)):
        l,m=rows[i]
        vr=0.;vi=0.
        for j in range(N):
            r,theta=p[j],p[N+j]
            v,d=_radial_impl(l,m,r)
            co=math.cos(m*theta);si=math.sin(m*theta)
            vr+=v*co;vi+=v*si
            if len(J):
                J[i,j]=d*co
                J[i,N+j]=-m*v*si
                if m:
                    J[im,j]=d*si
                    J[im,N+j]=m*v*co
        values[i]=vr
        if m:
            values[im]=vi
            im+=1


equal_rows_fast=compiled(_equal_rows)


def equal_rows(rows,p,jac=False):
    a=np.asarray(rows,dtype=np.int64)
    M=len(a)+np.count_nonzero(a[:,1])
    F=np.empty(M)
    J=np.empty((M,len(p))) if jac else np.empty((0,0))
    (equal_rows_fast or _equal_rows)(a,p,F,J)
    return J if jac else F


def _fixed_ring_tables(r,angles,m,degree,F,D,E):
    base=degree//2
    for j in range(len(r)):
        rr=r[j]
        for k in range(1,base+1):
            v,d=_radial_impl(2*k,0,rr)
            fac=math.sqrt(2*k+1)
            F[k-1,j]=fac*v
            D[k-1,j]=fac*d
            E[k-1,j]=0.
        if m<=degree:
            count=(degree-m)//2+1
            co=math.cos(angles[j]);si=math.sin(angles[j])
            for k in range(count):
                v,d=_radial_impl(2*k+m,m,rr)
                fac=math.sqrt(2*k+m+1)
                H=fac*v;dH=fac*d
                F[base+k,j]=H*co;F[base+count+k,j]=H*si
                D[base+k,j]=dH*co;D[base+count+k,j]=dH*si
                E[base+k,j]=-H*si;E[base+count+k,j]=H*co


fixed_ring_fast=compiled(_fixed_ring_tables)


def fixed_ring_tables(r,angles,m,degree):
    K=degree//2+(2*((degree-m)//2+1) if m<=degree else 0)
    F=np.empty((K,len(r)))
    D=np.empty_like(F);E=np.empty_like(F)
    (fixed_ring_fast or _fixed_ring_tables)(r,angles,m,degree,F,D,E)
    return F,D,E
