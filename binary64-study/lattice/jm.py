# Coppersmith/JM (modular, leading monomial r) box-size calculator.
# F(v) - r = 0 mod C, r bounded by C*eps.  Lattice: g_{v,c} = v * F^c * C^(m-c)
# for (v,c) with v in (m-c)*Base.  With lm = r the C's cancel and the
# Howgrave-Graham condition is   (1/dim) sum_{(v,c)} [v.logX + c*log(eps)] + slack < 0.
# Asymptotically: (D+1) * centroid(Base) . logX + log(eps) < 0 (D = dim of Base).
import itertools, math, sys

def hull_halfspaces(pts):
    """pts: list of tuples in R^D (D=2 or 3).  Return list of (normal, offset) with n.x <= off."""
    D = len(pts[0])
    hs = []
    for combo in itertools.combinations(range(len(pts)), D):
        P = [pts[k] for k in combo]
        if D == 2:
            (x0, y0), (x1, y1) = P
            n = (y1 - y0, x0 - x1)
        else:
            a = [P[1][k] - P[0][k] for k in range(3)]
            b = [P[2][k] - P[0][k] for k in range(3)]
            n = (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
        if all(abs(c) < 1e-12 for c in n):
            continue
        off = sum(n[k]*P[0][k] for k in range(D))
        vals = [sum(n[k]*q[k] for k in range(D)) - off for q in pts]
        if all(v <= 1e-9 for v in vals):
            hs.append((n, off))
        elif all(v >= -1e-9 for v in vals):
            hs.append((tuple(-c for c in n), -off))
    return hs

def points(hs, D, s, box):
    """integer points of s*Base"""
    rng = [range(0, int(math.floor(box[k]*s + 1e-9)) + 1) for k in range(D)]
    out = []
    for v in itertools.product(*rng):
        if all(sum(n[k]*v[k] for k in range(D)) <= off*s + 1e-9 for n, off in hs):
            out.append(v)
    return out

_stats = {}
def stats(verts, m):
    key = (tuple(verts), m)
    if key not in _stats:
        D = len(verts[0])
        hs = hull_halfspaces(verts)
        box = [max(p[k] for p in verts) for k in range(D)]
        sv = [0]*D; sc = 0; dim = 0
        for c in range(m + 1):
            for v in points(hs, D, m - c, box):
                for k in range(D): sv[k] += v[k]
                sc += c; dim += 1
        _stats[key] = (sv, sc, dim)
    return _stats[key]

def condition(verts, logX, logeps, m, gamma=1.02):
    """finite-m HG condition value (<0 means success). returns (value, dim)"""
    sv, sc, dim = stats(verts, m)
    tot = sum(sv[k]*logX[k] for k in range(len(sv))) + sc*logeps
    return tot/dim + dim*math.log2(gamma) + 0.5*math.log2(dim), dim

_cent = {}
def centroid(verts, S=None):
    key = tuple(verts)
    if key in _cent: return _cent[key]
    D = len(verts[0]); hs = hull_halfspaces(verts)
    if S is None: S = 200 if D == 2 else 40
    box = [max(p[k] for p in verts) for k in range(D)]
    pts = points(hs, D, S, box)
    _cent[key] = [sum(p[k] for p in pts)/len(pts)/S for k in range(D)]
    return _cent[key]

def asym(verts, logX, logeps):
    D = len(verts[0]); c = centroid(verts)
    return (D + 1)*sum(c[k]*logX[k] for k in range(D)) + logeps

def maxlog(f, lo=0.0, hi=200.0):
    """largest x with f(x) < 0 (f increasing)"""
    if f(lo) >= 0: return float('-inf')
    for _ in range(50):
        mid = (lo + hi)/2
        if f(mid) < 0: lo = mid
        else: hi = mid
    return lo

if __name__ == '__main__':
    for T in (100, 70):
        logeps = -(53 + T)
        logN = 63
        print(f"===== T={T}  log eps={logeps}  log N={logN}")
        # Case A: J fixed, variables (n, i); n*l(t0+i) has monomials n, n i, .., n i^d
        for d in (1, 2, 3):
            fams = {'thin(hull)': [(0, 0), (1, 0), (1, d)],
                    'square':     [(0, 0), (1, 0), (1, d), (0, d)]}
            best = None
            for s10 in range(0, 31):
                sig = s10/10*d
                vv = [(0, 0), (1, 0), (1, d), (0, sig)] if sig > 0 else fams['thin(hull)']
                L = maxlog(lambda li: asym(vv, (logN, li), logeps))
                if best is None or L > best[0]: best = (L, sig)
            fams[f'trap sig={best[1]:.1f}'] = [(0, 0), (1, 0), (1, d), (0, best[1])]
            for name, vv in fams.items():
                La = maxlog(lambda li: asym(vv, (logN, li), logeps))
                fin = []
                for m in (2, 3, 4, 6):
                    Lm = maxlog(lambda li: condition(vv, (logN, li), logeps, m)[0])
                    fin.append(f"m={m}:{Lm:5.1f}(dim {condition(vv,(logN,0),logeps,m)[1]})")
                print(f"A d_i={d} {name:14s} asym log2 I <= {La:5.1f} | " + " ".join(fin))
        # Case B: t fixed, variables (n, j); monomials n, j..j^d
        for d in (2, 3, 4, 5, 6):
            approx = 53 - (53 + T)/(d + 1)
            for name, vv in {'tri(hull)': [(0, 0), (1, 0), (0, d)],
                             'quad': [(0, 0), (1, 0), (1, d/2), (0, d)]}.items():
                La = maxlog(lambda lj: asym(vv, (logN, lj), logeps))
                Lm = maxlog(lambda lj: condition(vv, (logN, lj), logeps, 4)[0])
                print(f"B d_j={d} {name:10s} asym log2 L <= {La:5.1f}  m=4: {Lm:5.1f}   approx-limit {approx:5.1f}")
        # Case C: (n, i, j): need d_i log I and d_j log L tradeoff
        for di, dj in ((2, 3), (2, 4), (1, 3)):
            print(f"C d_i={di} d_j={dj}:")
            for li in (0, 5, 10, 15):
                best = (float('-inf'), None)
                for s in (0, 0.5, 1.0, 1.5):
                    for sj in (0, 0.5, 1.0):
                        vv = [(0, 0, 0), (1, 0, 0), (1, di, 0), (0, 0, dj)]
                        if s > 0: vv.append((0, s*di, 0))
                        if sj > 0: vv.append((0, s*di, sj*dj)) if s > 0 else vv.append((1, 0, sj*dj))
                        lj = maxlog(lambda lj: asym(vv, (logN, li, lj), logeps))
                        if lj > best[0]: best = (lj, (s, sj))
                print(f"   log I={li:3d}: best log L <= {best[0]:6.1f} (shape {best[1]})  approx-limit {53-(53+T)/(dj+1):.1f}")

