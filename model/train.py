"""Train the network from nothing.

    python3 train.py            about 50 minutes on two CPU cores
    python3 train.py quick      a two-minute run that only checks everything works; the result is useless

Stages:  teacher   a network six times bigger, with full-size weights
         student   the right size, still with full-size weights
         squash    2-bit and 4-bit weights, copying the teacher
         practice  it writes 120,000 rooms; the good ones become its next lesson, seven times over
"""
import collections, os, sys
import numpy as np
import corpus as C, network as N, judge as J
from corpus import ID, VOCAB

QUICK = 'quick' in sys.argv[1:]
OUT = os.path.join(C.HERE, 'build')
scale = 100 if QUICK else 1
SHARE = dict(C.QUOTA, O=.09, J=.03)
SHARE = {k: v / sum(SHARE.values()) for k, v in SHARE.items()}
OVERUSED = set('PRIEST DROWNED HIDEOUS DEAD PALE WHITE COLD STRANGE WARM'.split())


def stage(name, make):
    f = os.path.join(OUT, f'{name}{"_quick" if QUICK else ""}.npz')
    if not os.path.exists(f):
        N.save(make(), f)
    return N.load(f)


def good(g, a, o):
    """The detail lines of a room worth learning from, or None."""
    if not 4 <= len(o) < 38 or o[-1] != '.':
        return None
    s, d = J.split(o), J.details(o)
    if not 1 <= len(d) <= 3 or len(set(s)) < len(s) or len(s) - len(d) > 1:
        return None
    return d if all(J.fits(g, a, x) and not J.quarantined(x) for x in d) else None


def choose(items, n, r):
    """n rooms, picked so each kind of line gets its share and nothing common takes over. An item is (example, detail lines)."""
    lines = collections.Counter(s for _, d in items for s in d)
    pats = collections.Counter(J.PATTERN.get(s, '?') for _, d in items for s in d)
    words = collections.Counter(w for _, d in items for s in d for w in set(s.split()) & OVERUSED)
    base = np.array([np.mean([(2 / lines[s]) ** .6 / pats[J.PATTERN.get(s, '?')] ** .5 for s in d])
                     * (1 if len(d) == 2 else .22)
                     * np.prod([.8 if words[w] > len(items) * .08 else 1 for s in d for w in set(s.split())]) for _, d in items])
    kinds = [[J.kind(s) for s in d] for _, d in items]
    f = {k: 1. for k in SHARE}
    for _ in range(25):
        w = base * np.array([np.prod([f[k] for k in ks]) ** (1 / len(ks)) for ks in kinds])
        w /= w.sum()
        h = collections.defaultdict(float)
        for x, ks in zip(w, kinds):
            for k in ks:
                h[k] += x
        t = sum(h.values())
        f = {k: min(f[k] * (SHARE[k] / max(h[k] / t, 1e-4)) ** .7, 1e4) for k in f}
    return [items[i][0] for i in r.choice(len(items), min(n, len(items)), replace=False, p=w)]


def practice(p, docs, rounds=7, lr=2.5e-3, real_share=.08):
    A, P = [ID[x] for x in C.A_TOK] + [ID['a:?']], [ID[x] for x in C.P_TOK]
    bank = []
    for k in range(rounds):
        w, r, found = N.weights(p, True), np.random.RandomState(k), {}
        for j, (T, cut) in enumerate(((.85, .12), (1.05, .08), (1.3, .05))):
            for g, a, o in N.write_rooms(w, 40000 // (10 if QUICK else 1), 900 + 10 * k + j, T, cut):
                d = good(g, a, o)
                if d and any(s not in J.SEEN or s in J.BORROWED for s in d):    # only rooms with something new in them
                    x = np.array(([A[a]] if a >= 0 else []) + [P[g], 2] + [ID[y] for y in o] + [0], np.int32)
                    found.setdefault(x.tobytes(), (x, d))
        mine = choose(list(found.values()), min(12000, len(found) // 2), r)
        real = []                                              # some real rooms too, so a forgotten kind can come back
        for i in r.permutation(len(docs))[:20000 // (10 if QUICK else 1)]:
            y = docs[i]
            d = J.details([VOCAB[t] for t in y[list(y).index(2) + 1:-1]])
            if d:
                real.append((y, d))
        real = choose(real, 8000, r)
        bank = [bank[i] for i in r.permutation(len(bank))[:12000]] + mine
        mix = bank + [real[i % len(real)] for i in range(int(len(bank) * real_share / (1 - real_share)))]
        p = N.train(p, mix, 3000 // scale, lr * (1 - .7 * k / rounds), True, f'practice {k + 1}', seed=70 + k)
        N.save(p, os.path.join(OUT, f'practice_{k + 1}{"_quick" if QUICK else ""}.npz'))
        print(f'round {k + 1}: {len(found):,} usable rooms\n' + J.report(N.write_rooms(N.weights(p, True), 4000, 3)), flush=True)
    return p


if __name__ == '__main__':
    rnd = lambda s: np.random.RandomState(s)
    r = rnd(1)
    docs = [C.doc(r) for _ in range(150000 // scale)]
    teacher = stage('teacher', lambda: N.train(N.init(160, 48, 5), docs, 11000 // scale, 4e-3, False, 'teacher'))
    print(f'teacher: {N.test_bits(teacher, False):.3f} bits a word on fresh rooms', flush=True)
    student = stage('student', lambda: N.train(N.init(N.H, N.E, 1), docs, 12000 // scale, 5e-3, False, 'student', teacher))
    print(f'student: {N.test_bits(student, False):.3f}', flush=True)
    squash = stage('squash', lambda: N.train(N.add_scales(student), docs, 20000 // scale, 4e-3, True, 'squash', teacher, seed=3))
    print(f'squashed: {N.test_bits(squash, True):.3f}', flush=True)
    # an untrained network writes nothing worth practising on, so the quick check borrows the finished one
    p = practice(N.load(os.path.join(C.HERE, 'weights', 'gothic-four.npz')) if QUICK else squash, docs)
    f = os.path.join(OUT, 'quick.npz' if QUICK else 'trained.npz')
    N.save(p, f)
    print('saved', f)
