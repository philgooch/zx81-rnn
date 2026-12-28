"""Sorting what the network writes into: recited, invented but sensible, and off script."""
import collections, os, pickle, zlib
import numpy as np
import corpus as C

join = ' '.join
SEEN, FULL, BORROWED = (set(map(join, s)) for s in (C.SEEN, C.FULL, C.BORROWED))
OPENINGS = set(map(join, C.openings()))

_F = os.path.join(C.HERE, 'build', 'language.pkl')
if os.path.exists(_F):
    with open(_F, 'rb') as f:
        PLAIN, WITH_ADJ = pickle.load(f)
else:
    PLAIN, WITH_ADJ = C.sentences(), {a: C.sentences(m) for a, m in C.COVERS.items()}
    os.makedirs(os.path.dirname(_F), exist_ok=True)
    with open(_F, 'wb') as f:
        pickle.dump((PLAIN, WITH_ADJ), f)

PATTERN, KIND, FITS, FITS_ADJ = {}, {}, {}, {}                 # sentence -> its pattern and kind; place -> what fits there
for d in [PLAIN, *WITH_ADJ.values()]:
    for g, o in d.items():
        for _, a, s in o:
            for t in a:
                PATTERN.setdefault(join(t), s)
                KIND.setdefault(join(t), C.FAMILY[s])
for g, o in PLAIN.items():
    FITS[g] = set(join(t) for _, a, _ in o for t in a) | set(map(join, C.LINES['borrowed'].get(g, ())))
for a, d in WITH_ADJ.items():
    for g, o in d.items():
        FITS_ADJ[(a, g)] = set(join(t) for _, x, _ in o for t in x)
DESCRIBED = {a: set(map(join, v)) for a, v in C.LINES['described'].items()}


def kind(s):
    return 'O' if s in BORROWED else KIND.get(s, 'J')          # O = borrowed from an old author, J = goes with an adjective


def split(words):
    return [s.strip() + ' .' for s in join(words).split(' .') if s.strip()]


def details(words):
    return [s for s in split(words) if s not in OPENINGS]


def fits(g, a, s):
    n = C.NAMES[g]
    an = C.ADJECTIVES[a]['name'] if 0 <= a < len(C.ADJECTIVES) else None
    return s in FITS[n] or bool(an) and (s in FITS_ADJ.get((an, n), ()) or s in DESCRIBED.get(an, ()))


def quarantined(s):
    """Half the held-back lines are never rewarded in practice, so inventing one of these is a fair test."""
    return s not in SEEN and zlib.crc32(s.encode()) % 2 == 0


def report(rooms):
    L = [(g, a, s) for g, a, o in rooms for s in details(o)]
    pc = lambda v: f'{np.mean(list(v)):.0%}'
    two = pc(len(details(o)) >= 2 for *_, o in rooms)
    kinds = collections.Counter(kind(s) if s in FULL or s in SEEN else '?' for *_, s in L)
    return '\n'.join([
        f'  recited {pc(s in SEEN for *_, s in L)}, invented but sensible {pc(s in FULL and s not in SEEN for *_, s in L)}, '
        f'off script {pc(s not in FULL and s not in SEEN for *_, s in L)}',
        f'  true to the place {pc(fits(*x) for x in L)}, two lines or more {two}, never-rewarded inventions {pc(s in FULL and quarantined(s) for *_, s in L)}',
        '  kinds: ' + ', '.join(f'{k} {v / len(L):.0%}' for k, v in sorted(kinds.items()))])
