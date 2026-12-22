import math
L2=math.log2
def lg(v): return L2(v) if v>0 else float('-inf')
# compoundn: pairs (x,n), x binary64 > -1, n int64, nontrivial if 2^-54 <= |n*log1p x| <= 745
NMAX=2.0**63
def cn_counts(N0=None,Bmax=None,Kacc=None):
    tot=0.0
    for sgn in (1,-1):
        for ex in range(-1074,1024):
            x=1.5*2.0**ex*sgn
            if x<=-1: 
                # x in (-1,-1/2]: ex=-1 negative
                continue
            if sgn<0 and ex==-1: x=-0.75
            l=abs(math.log1p(x))
            if l==0: continue
            nlo=2.0**-54/l; nhi=min(NMAX,745/l)
            if Bmax is not None or Kacc is not None:
                a=max(0,52-ex)
                bits=a+L2(1+x) if x>-1 else a
                lim=((Bmax if Bmax else Kacc)-54)/max(bits,1e-9)
                nhi=min(nhi,lim)
            if N0 is not None: nhi=min(nhi,N0)
            if nhi>nlo: tot+= 2*(nhi-max(nlo,1)) * 2.0**52 if nhi>=1 else 0
    return tot
print("compoundn total nontrivial pairs log2 =", lg(cn_counts()))
for N0 in (2,8,64,2**10,2**13,2**20,2**32,2**53):
    print(" |n|<=2^%.0f:"%L2(N0), "%.1f"%lg(cn_counts(N0=N0)))
for B in (248,1024,4096,8192,65536):
    print(" exact/Liouville bits<=%d:"%B, "%.1f"%lg(cn_counts(Bmax=B)))
# rootn: x>0 (2^63 floats incl subnormal ~ 2^62.x), n nonzero int64: all pairs nontrivial-ish
print("rootn total log2 =", L2(2**62*2*2**63))
for N in (3,64,1024,2**13):
    print(" rootn |n|<=%d: %.1f"%(N, L2(2**62*2*N)))
