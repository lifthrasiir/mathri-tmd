"""Check a hit file of mathri-tmd exactly, and compare it with a reference list or another hit file.

For every hit "t q d" it recomputes Z = 2^(53-q) |f(x)| with arb, checks that Z is in [2^53, 2^54), that the
GPU's distance estimate d * 2^-64 is within 2^-40 of the true signed distance to the nearest integer, and the
hardness m = -log2 |distance|.

--ref FILE   a list of hex floats (one per line, '#' comments; CORE-MATH .wc files work): every listed input
             inside the searched spans (V lines) must be a hit unless its exact m is below --mout.
--cmp FILE   another hit file over the same spans: the inputs with exact m >= --mout must agree.

A span's q of -1 means that q varies inside it (qscan); it is then recomputed per input. An "R Q i0 i1" line
restricts the searched inputs to those with (t - 2^52) mod Q in [i0, i1).
"""
import argparse
import bisect
import sys
import time

from flint import arb, ctx

from funcs import value


def read_hits(fn):
    hdr, spans, hits, ovf = {"res": None}, [], {}, 0
    for line in open(fn):
        p = line.split()
        if not p:
            continue
        if p[0] == "F":
            hdr["func"] = p[1]
        elif p[0] == "E":
            hdr["e"], hdr["sgn"] = int(p[1]), int(p[2])
        elif p[0] == "R":
            hdr["res"] = (int(p[1]), int(p[2]), int(p[3]))
        elif p[0] == "V":
            spans.append((int(p[1]), int(p[2]), int(p[3])))
        elif p[0] == "OVERFLOW":
            ovf += 1
        else:
            hits[int(p[0])] = (int(p[1]), int(p[2]))
    return hdr, spans, hits, ovf


class Exact:
    def __init__(self, hdr):
        self.f, self.e, self.sgn = hdr["func"], hdr["e"], hdr["sgn"]

    def x(self, t):
        return self.sgn * t * arb(2) ** (self.e - 53)

    def dist(self, t, q):
        """Signed distance of Z to the nearest integer, as an arb ball (Z must be in [2^53, 2^54)).
        q < 0 means unknown: it is derived from f(x)."""
        for prec in (256, 1024, 4096):
            ctx.prec = prec
            if q < 0:
                y = abs(value(self.f, self.x(t)))
                q = int((y.log() / arb(2).log()).mid().floor().unique_fmpz())
                q += -1 if y < arb(2) ** q else 1 if y >= arb(2) ** (q + 1) else 0
            Z = abs(value(self.f, self.x(t))) * arb(2) ** (53 - q)
            if not (Z >= arb(2) ** 53 and Z < arb(2) ** 54):
                raise ValueError(f"t={t} q={q}: Z outside [2^53, 2^54)")
            r = (Z + arb(1) / 2).floor()
            if r.is_exact():
                d = Z - r
                if d.is_exact() or not d.contains(0) or prec == 4096:
                    return d
        return d

    @staticmethod
    def hardness(d):
        if d.is_exact() and d.is_zero():
            return float("inf")
        if d.contains(0):
            return 999.0
        return float(-(abs(d).log() / arb(2).log()).mid())

    def m(self, t, q):
        return self.hardness(self.dist(t, q))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("hits")
    ap.add_argument("--mout", type=float, default=36, help="hardness threshold the run was made with")
    ap.add_argument("--ref")
    ap.add_argument("--cmp")
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    hdr, spans, hits, ovf = read_hits(a.hits)
    ex = Exact(hdr)
    t0 = time.time()
    bad, ms = 0, {}
    for t, (q, dg) in hits.items():
        d = ex.dist(t, q)
        if abs(float(d.mid()) - dg * 2.0**-64) > 2.0**-40:
            bad += 1
            if bad <= 5:
                print(f"  estimate mismatch t={t}: exact {float(d.mid()):.6e}, GPU {dg * 2.0**-64:.6e}")
        ms[t] = ex.hardness(d)
    hx = lambda t: float.hex(ex.sgn * t * 2.0 ** (ex.e - 53))
    nin = sum(tb - ta for ta, tb, _ in spans)
    print(f"{hdr['func']} e={ex.e} sgn={ex.sgn}: {len(spans)} spans, 2^{nin.bit_length() - 1 if nin else 0}+ inputs; "
          f"{len(hits)} hits verified in {time.time() - t0:.1f}s; estimate mismatches {bad}; overflow markers {ovf}; "
          f"exact m >= {a.mout:g}: {sum(1 for m in ms.values() if m >= a.mout)}")
    top = sorted(((m, t) for t, m in ms.items()), reverse=True)[:a.top]
    print("hardest:", ", ".join(f"{hx(t)} (m={m:.2f})" for m, t in top))
    ok = bad == 0 and ovf == 0

    span_q = sorted(spans)

    def q_of(t):
        i = bisect.bisect_right(span_q, (t, float("inf"), 0)) - 1
        if i >= 0 and span_q[i][0] <= t < span_q[i][1]:
            if hdr["res"] and not (hdr["res"][1] <= (t - (1 << 52)) % hdr["res"][0] < hdr["res"][2]):
                return None
            return span_q[i][2]
        return None

    if a.ref:
        ref = set()
        for line in open(a.ref):
            s = line.split("#")[0].strip()
            try:
                x = float.fromhex(s)
            except ValueError:
                continue
            if x == 0 or (x < 0) != (ex.sgn < 0):
                continue
            t, rem = divmod(abs(x) * 2.0 ** (53 - ex.e), 1)
            if rem == 0 and (1 << 52) <= t < (1 << 53) and q_of(int(t)) is not None:
                ref.add(int(t))
        miss = sorted(t for t in ref if t not in hits)
        hard_miss = [(t, m) for t in miss if (m := ex.m(t, q_of(t))) >= a.mout]
        rm = sorted(ms[t] for t in ref if t in ms)
        print(f"reference: {len(ref)} inputs in the searched spans, {len(miss)} not hit, of which {len(hard_miss)} with m >= {a.mout:g}",
              [(hx(t), round(m, 2)) for t, m in hard_miss[:5]])
        if rm:
            extra = sorted(((m, t) for t, m in ms.items() if m >= rm[0] and t not in ref), reverse=True)
            print(f"reference m range {rm[0]:.2f}..{rm[-1]:.2f}; hits with m >= {rm[0]:.2f} not in the reference: {len(extra)}",
                  [(hx(t), round(m, 2)) for m, t in extra[:5]])
        ok = ok and not hard_miss
    if a.cmp:
        h2, sp2, hits2, ovf2 = read_hits(a.cmp)
        if sorted(sp2) != span_q or (h2.get("func"), h2.get("e"), h2.get("sgn")) != (hdr["func"], ex.e, ex.sgn):
            print("cmp: different function or spans")
            ok = False
        else:
            m2 = {t: ex.m(t, q) for t, (q, _) in hits2.items()}
            A = {t for t, m in ms.items() if m >= a.mout}
            B = {t for t, m in m2.items() if m >= a.mout}
            print(f"cmp: {len(A)} vs {len(B)} inputs with m >= {a.mout:g}; only here {len(A - B)}, only there {len(B - A)}")
            ok = ok and A == B
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
