"""Exact rational lower bounds for prescribed-weight degree-51 disk rules."""
from fractions import Fraction
from math import comb,factorial


def bounds():
    t0=Fraction(9920915,10**7)
    n=13
    # Shifted P_13(t0)<0 and P_13(1)=1 imply a root above t0.
    p13=sum((-1)**(n-k)*comb(n,k)*comb(n+k,k)*t0**k for k in range(n+1))
    assert p13<0
    K=Fraction(0)
    for n in range(26):
        for m in range(n%2,n+1,2):
            p=(n-m)//2
            q=[Fraction(0)]*(p+1)
            for j in range(p+1):
                q[p-j]=Fraction((-1)**j*factorial(n-j),factorial(j)*factorial((n+m)//2-j)*factorial(p-j))
            # All Taylor coefficients nonnegative -> polynomial positive and
            # nondecreasing on [t0,1]. Each summand of K is nondecreasing.
            for j in range(p+1):
                assert sum(comb(i,j)*q[i]*t0**(i-j) for i in range(j,p+1))>0
            value=sum(q[i]*t0**i for i in range(p+1))
            K+=(n+1)*(1 if m==0 else 2)*t0**m*value**2
    assert 2274<K<2275
    S=sum(Fraction(comb(2*j,j),4**j*(j+1)) for j in range(26))
    # N>=K for equal weights. For p_i=r_i/sum r, N>=S sqrt(t0) K.
    # Square both sides to avoid floating-point square roots.
    assert 4031**2<S*S*t0*K*K<4032**2
    return 2275,4032,K,S


if __name__=="__main__":
    eq,tw,K,S=bounds()
    print("EQW",eq,"TW",tw,"K(t0)",float(K),"series",float(S))
