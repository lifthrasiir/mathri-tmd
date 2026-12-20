"""Write the sweep's table of ln(J0 / 2^24) for J0 = 2^24 + 256*k, k < 2^16: 256-bit fixed point, round to nearest,
as 4 little-endian u64 per entry (least significant first)."""
import argparse
import struct

from flint import arb, ctx

ctx.prec = 320
P = 256


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('-o', '--out', required=True)
    args = ap.parse_args()
    ln2_24 = 24 * arb.const_log2()
    scale = arb(2) ** 256
    with open(args.out, 'wb') as f:
        for k in range(1 << 16):
            v = ((arb((1 << 24) + P * k).log() - ln2_24) * scale)
            m, e = v.mid().man_exp()
            m, e = int(m), int(e)
            n = m << e if e >= 0 else (m + (1 << (-e - 1))) >> -e
            assert v.rad() < 0.25 and 0 <= n < 1 << 256
            f.write(struct.pack('<4Q', *((n >> (64 * i)) & ((1 << 64) - 1) for i in range(4))))


if __name__ == '__main__':
    main()
