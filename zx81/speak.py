"""The whole ZX81 program in Python: what you type -> what it prints, given the same random seed.

    python3 speak.py "DARK CELLAR" "OPEN CHEST" "GO NORTH"
"""
import random, sys
import build as B, whole as W
from whole import C, np, EQ, H, I
from commands import GROUPS, IN_FULL, THINK_FIRST, WANDER

NEW, OLD, TOKENS, NOUT = B.NEW, B.OLD, B.TOKENS, B.NOUT
BAR, STOP = C.ID['|'], C.ID['.']
KIND = {w: k for k, g in enumerate(GROUPS) for w in g}         # 0 deed, 1 leaving, 2 direction, 3 small word, 4 needs no THE
FULL = {w[0]: w for w in IN_FULL}
last_wander = [0]


def shuffle(x):                                                # the Z80's random numbers: 16-bit xorshift
    x ^= (x << 7) & 65535
    x ^= x >> 9
    return x ^ (x << 8) & 65535


def wander(seed):
    while True:
        seed = shuffle(seed)
        v = seed & 63
        if v < len(WANDER) and v != last_wander[0]:
            last_wander[0] = v
            return WANDER[v], seed


def place_in(w):                                               # the last word, and the one before unless it is a command word
    return ' '.join(w[-2:] if len(w) > 1 and KIND.get(w[-2], 5) in (2, 5) else w[-1:])


def understand(line, here, seed):
    """-> (what to print first, where you are now, carry on without introducing the place?, seed)"""
    w = line.split()
    k = KIND.get(w[0], 5)
    if k > 2 or k == 2 and len(w) > 1:
        return '', place_in(w), False, seed
    o = ['YOU'] + ['GO'] * (k == 2) + [FULL.get(w[0], w[0]) if k == 2 else w[0]]
    want_the = True
    for x in w[1:]:
        c = KIND.get(x, 5)
        if want_the and c not in (2, 3, 4):
            o.append('THE')
        o.append(FULL.get(x, x) if c == 2 else x)
        want_the = c in (2, 3)
    o = ' '.join(o) + '.'
    if k == 0 and here:
        return o, here, True, seed
    if w[-1] in C.PLACE_OF:
        return o, place_in(w), True, seed
    p, seed = wander(seed)
    return o, p, k == 0, seed


def think(place, seed, carry_on=False):
    """The network's words, as token numbers."""
    w = place.split()
    noun, adj = w[-1], w[-2] if len(w) > 1 else None
    e0 = EQ[C.ID[C.P_TOK[C.PLACE_OF.get(noun, C.ANY)]]].copy()
    if adj:
        e0 += EQ[C.ID[C.A_TOK[C.ADJ_OF[adj]] if adj in C.ADJ_OF else 'a:?']]
    h, t, out, sentences = np.zeros(H, I), BAR, [], 0
    if carry_on:
        for x in THINK_FIRST:
            h, t, seed = W.step(h, EQ[t] + e0), C.ID[x], shuffle(seed)
    for _ in range(40):
        h = W.step(h, EQ[t] + e0)
        s = W.score(h)[OLD[:NOUT]].copy()
        if not adj:
            s[NEW['#']] = -20000
        reach = len(W.CHANCE) if t in (BAR, STOP) else W.REACH
        chance = np.array([W.CHANCE[d] if d < reach else 0 for d in s.max() - s])
        seed = shuffle(seed)
        i = int(np.searchsorted(np.cumsum(chance), seed % int(chance.sum()), side='right'))
        out.append(i)
        if i == 0:
            break
        t = OLD[i]
        if TOKENS[i] == '.':
            sentences += 1
            stops = [k + 1 for k, x in enumerate(out) if x == i]
            said = [out[a:b] for a, b in zip([0] + stops, stops)]
            if said[-1] in said[:-1]:                          # it has just repeated itself: rub that out
                del out[len(out) - len(said[-1]):]
                sentences -= 1
            elif sentences == 4:
                break
    return out, adj or '', noun


def show(out, adj, noun):
    """Token numbers -> text, with A/AN/THE and THE RUINS LIE rather than LIES."""
    t, r = [TOKENS[i] for i in out if i], []
    plural = noun.endswith('S') and not noun.endswith('SS')
    for i, y in enumerate(t):
        after = t[i+1] if i + 1 < len(t) else ''
        word = noun if y == '@' else adj if y == '#' else y
        if y == 'A':
            f = noun if after == '@' else adj if after == '#' else after
            word = 'THE' if noun.endswith('S') and after in ('@', '#') else 'AN' if f[:1] in tuple('AEIOU') else 'A'
        if plural and y == '+S' and i > 1 and t[i-2] == '@':
            continue
        if plural and i and t[i-1] == '@' and y.endswith('S') and y != '+S':
            word = {'IS': 'ARE', 'HAS': 'HAVE'}.get(y, y[:-1])
        if y in ('.', ',', '+S') and r:
            r[-1] += 'S' if y == '+S' else y
        else:
            r.append(word)
    return ' '.join(r)


def reply(line, here, seed):
    """-> (text, tokens, where you are now)"""
    first, here, carry_on, seed = understand(line, here, seed)
    out, adj, noun = think(here, seed, carry_on)
    return (first + ' ' + show(out, adj, noun)).strip(), out, here


if __name__ == '__main__':
    here = ''
    for line in sys.argv[1:] or ['DARK CELLAR', 'OPEN CHEST', 'GO NORTH', 'LOOK AT STONE']:
        text, _, here = reply(line.upper(), here, random.randrange(1, 65536))
        print(f'> {line.upper()}\n{text}\n')
