"""The network in whole numbers, step for step what the Z80 program does.

    python3 whole.py        compare it with the original, bit for bit of English

Set WEIGHTS=file.npz to use a network other than ../model/weights/gothic-four.npz.
"""
import math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
import corpus as C, network as N

FILE = os.environ.get('WEIGHTS') or os.path.join(HERE, '..', 'model', 'weights', 'gothic-four.npz')
w = {k: np.array(v, np.float64) for k, v in N.weights(N.load(FILE), True).items()}
H, E, I = N.H, N.E, np.int64
T, CUT, START = .85, .15, .15                                  # how adventurous it is; START loosens CUT at the start of a sentence


def odd(a):
    """Squashed weights -> odd whole numbers (-3 -1 1 3, or -15..15) and the size of one unit."""
    s = 2 * np.abs(np.round(a, 12)).min()
    return np.round(2 * a / s).astype(I), s / 2


UQ = [odd(w['U'][:, i*H:(i+1)*H]) for i in range(3)]
WQ = [odd(w['W'][:, i*H:(i+1)*H]) for i in range(3)]
EQ, sE = odd(w['Em'])
PQ, sP = odd(w['Pj'])
UU, WW = np.concatenate([q for q, _ in UQ], 1), np.concatenate([q for q, _ in WQ], 1)

S = 32                                                         # 32 = 1.0 going into the curves below; 127 = 1.0 in memory
MU = [int(round(s / 127 * S * 256 * 16)) for _, s in UQ]
MW = [int(round(s * sE * S * 256)) for _, s in WQ]
MP = int(round(sP / 127 * 16 * 256 * 2 * 64))
assert max(MU + MW + [MP]) < 256, 'these weights are too large for one-byte multipliers'
BIAS = np.round(w['b'] * S).astype(I)
SIGMOID = np.array([min(255, round(256 / (1 + math.exp(-i / 16)))) for i in range(-128, 128)])
TANH = np.array([round(127 * math.tanh(i / 32)) for i in range(-128, 128)])

unit = sE / 16
UNIT = unit * 32                                               # one point of score, in natural-log units
WORD_BIAS = np.round(np.round(w['ob'][:C.NOUT] / unit).astype(I) / 32).astype(I)
CHANCE = [round(255 * math.exp(-d * UNIT / T)) for d in range(int(-math.log(CUT * START) * T / unit / 32) + 1)]
REACH = int(-math.log(CUT) * T / UNIT) + 1                     # how far down CHANCE to look in mid-sentence


def table(x, shift, levels):
    """Every possible sum of a few inputs times their weights, top byte only. x: 4 inputs (2-bit) or 1-2 inputs (4-bit)."""
    d = [int(v) << (9 - shift) for v in x]
    t = sum(d)
    o = [0x8080 - levels // 2 * t + (t >> 1)]
    for v in d:
        o = [a + k * v for k in range(levels) for a in o]
    return np.array([(v >> 8) & 255 for v in o])


def rows(Q, levels):
    q = (Q + levels - 1) // 2
    k = 2 if levels == 4 else 4
    g = 4 if levels == 4 else 1 if len(Q) == H else 2
    return [sum(q[a + i] << (k * i) for i in range(g)) for a in range(0, len(Q), g)], g, levels


def matmul(x, R, shift):
    r, g, levels = R
    return sum(table(x[i*g:i*g+g], shift, levels)[row] for i, row in enumerate(r)) - 128 * len(r)


RU, RW, RP, RE = rows(UU, 4), rows(WW, 4), rows(PQ, 16), rows(EQ[:C.NOUT].T, 16)
scale = lambda x, a: (x * a + 128) >> 8
byte = lambda x: np.clip(x, -128, 127)
each = lambda x, m: np.concatenate([scale(x[i*H:i*H+H], m[i]) for i in range(3)])


def step(h, e):
    u, f = each(matmul(h, RU, 4), MU), each(matmul(e, RW, 2) * 4, MW) + BIAS
    z = SIGMOID[byte((u[:H] + f[:H]) >> 1) + 128]
    r = SIGMOID[byte((u[H:2*H] + f[H:2*H]) >> 1) + 128]
    n = TANH[byte(scale(u[2*H:], r) + f[2*H:]) + 128]
    return h + scale(n - h, z)


def score(h):
    return matmul(byte((scale(matmul(h, RP, 4), MP) + 4) >> 3), RE, 5) + WORD_BIAS


if __name__ == '__main__':
    r, a, b, n, same = np.random.RandomState(77), 0, 0, 0, 0
    import jax.numpy as jnp
    fw = {k: jnp.array(v) for k, v in w.items()}
    for _ in range(400):
        x = C.doc(r)
        j = list(x).index(2)
        e0, h = sum(EQ[y] for y in x[:j]), np.zeros(H, I)
        X, Y, _ = N.pad([x])
        real = np.array(N.run(fw, X, True))[:, 0, :C.NOUT].astype(np.float64)
        for i in range(j, len(x) - 1):
            h = step(h, EQ[x[i]] + e0)
            p, q = score(h) * UNIT, real[i - j]
            p[[1, 2]] = -30
            p, q = p - np.logaddexp.reduce(p), q - np.logaddexp.reduce(q)
            a, b, n, same = a - p[x[i+1]], b - q[x[i+1]], n + 1, same + (p.argmax() == q.argmax())
    print(f'whole numbers {a / n / math.log(2):.3f} bits a word, original {b / n / math.log(2):.3f}, same first choice {same / n:.1%}')
