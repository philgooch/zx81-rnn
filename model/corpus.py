"""The training text: sentence patterns filled in with whatever belongs in each kind of place.

About 91,000 different sentences are possible. The network is shown some 7,400 of them and the rest
are held back, so that evaluate.py can tell inventing from reciting.

A room is a list of word units:   YOU FIND A @ . SOMETHING WAIT +S UNDER THE STONE +S .
    @  = the place you typed      #  = the adjective you typed      +S = stick an S on the last word
"""
import collections, itertools, os, pickle, random, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, 'build', 'lines.pkl')


def rows(name):
    with open(os.path.join(HERE, 'data', name)) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith('# ')]


# ---------------------------------------------------------------- places, adjectives and the dictionary
PLACES, ADJECTIVES = [], []
for l in rows('places.txt'):
    head, words = l.split(':')
    name, prep = head.split()
    PLACES.append(dict(name=name, prep=prep, words=words.split()))
for l in rows('adjectives.txt'):
    name, words = l.split(':')
    ADJECTIVES.append(dict(name=name, words=words.split()))
NAMES = [g['name'] for g in PLACES]
PLACE_OF = {w: i for i, g in enumerate(PLACES) for w in g['words']}
ADJ_OF = {w: i for i, g in enumerate(ADJECTIVES) for w in g['words']}
ANY = NAMES.index('any')

WORDS = ' '.join(rows('words.txt')).split()                    # everything it can say
KNOWN = set(WORDS)
P_TOK = ['p:' + g['name'] for g in PLACES]                     # what kind of place you are in
A_TOK = ['a:' + g['name'] for g in ADJECTIVES]                 # what kind of adjective you used
VOCAB = ['END', 'UNK', '|'] + WORDS + A_TOK + P_TOK + ['a:?']  # | = start
ID = {w: i for i, w in enumerate(VOCAB)}
NOUT = 3 + len(WORDS)                                          # only these can be chosen


def units(s):
    """'THE STONES ARE WET.' -> ('THE','STONE','+S','ARE','WET','.')"""
    o = []
    for w in re.findall(r'[A-Z]+|[@#.,]', s):
        if w == 'AN':
            o.append('A')
        elif len(w) > 3 and w.endswith('S') and not w.endswith('SS') and w[:-1] in KNOWN:
            o += [w[:-1], '+S']
        else:
            o.append(w)
    return tuple(o)


def expand(s):
    """'A [B|C]' -> ['A B', 'A C']"""
    p = re.split(r'(\[[^\]]*\])', s)
    return [''.join(c) for c in itertools.product(*[x[1:-1].split('|') if x.startswith('[') else [x] for x in p])]


def show(t, adj='', noun='@'):
    """Word units -> readable text."""
    if noun.endswith('S'):
        t = ['THE' if y == 'A' and (t[i+1:i+2] == ['@'] or t[i+1:i+3] == ['#', '@']) else y for i, y in enumerate(t)]
    s = ' '.join(noun if y == '@' else adj if y == '#' else y for y in t)
    s = re.sub(r'\bA (?=[AEIOU])', 'AN ', s)
    return re.sub(r'\s+', ' ', re.sub(r' ([.,])', r'\1', s.replace(' +S', 'S'))).strip()


# ---------------------------------------------------------------- filling in the patterns
THINGS = {}
for l in rows('things.txt'):
    if l[0] == '[':
        THINGS[l[1:-1]] = cur = {}
    else:
        k, v = l.split(': ')
        cur[k] = v
PATTERNS, FAMILY = [], {}                                      # (weight, pattern); pattern -> kind of line
for l in rows('sentences.txt'):
    f, w, s = l.split(' ', 2)
    PATTERNS.append((w, s))
    FAMILY[s] = f

# How often each kind of line should turn up. Without this, finds and warnings die out in training.
QUOTA = dict(F=.17, W=.13, Y=.18, A=.20, N=.12, S=.08, T=.04, P=.04)

# What an adjective can be covered in: a COLD place has ICE or FROST.
COVERS = dict(COLD='ICE|FROST', HAUNTED='SHADOW|DEATH', RUINED='IVY|DUST|DECAY', ABANDONED='DUST|DECAY',
              FLOODED='WATER|SLIME', BURNED='ASHES|SMOKE', DARK='SHADOW|DARKNESS', OLD='DUST|DECAY',
              BLOODY='BLOOD', MISTY='MIST|FOG')
# Sense checks: what can be WET WITH what, what can be NOT EMPTY, what can't be broken.
GOES_WITH = {'WET': 'BLOOD SLIME WATER MIST', 'COLD': 'FROST ICE FOG MIST DEATH', 'BLACK': 'MOULD SMOKE ROT DECAY SHADOW EARTH',
             'DAMP': 'MOULD SLIME MIST FOG MOSS', 'WARM': 'BLOOD', 'GREEN': 'MOSS SLIME MOULD IVY WEED ROT', 'RED': 'BLOOD',
             'GREY': 'DUST ASHES FROST FOG', 'THICK': 'DUST SMOKE FROST ICE MOSS IVY MOULD SLIME'}
HOLLOW = set('COFFINS BOXES WALLS GRAVES MIRRORS PORTRAITS CHAIRS SHEETS TREES HOUSES BRANCHES WINDOWS STATUES COFFIN BOX GRAVE '
             'MIRROR PORTRAIT CHAIR SHEET BED HOUSE TOMB SKULL WALL WATER SEA ROOM TOWER HOLD ICE'.split())
SOFT = set('CANDLES LAMPS LIGHTS STARS WAVES CLOUDS FLIES WORDS MOON WIND SEA WATER MIST FOG FIRE DARKNESS SILENCE'.split())
SOFT_NO = re.compile(r'WET|DAMP|WARM|BROKEN|COVERS|DRIPS|RUNS DOWN|CREEPS|FROM THE|LEAN|FILLS')
SILLY = re.compile(r'(DO NOT (SLEEP|SPEAK|HIDE|WAIT)|YOUR OWN \w+ \w+|YOU SEE .*) BEHIND YOU|DO NOT \w+ (FAR|AT)|FISH (CREEP|WHISPER|COME)')

OPENINGS = ['YOU [STAND|ARE|WAKE] {P} A # @.', 'YOU [ENTER|FIND|HAVE COME TO] A # @.', 'YOU FIND YOURSELF {P} A # @.',
            'THIS IS A # @.', 'A # @ LIES BEFORE YOU.', 'THERE IS NO WAY OUT OF THE # @.', 'YOU ARE LOST {P} A # @.',
            'YOU ARE NOT ALONE {P} THE # @.', 'YOU HAVE SEEN THIS # @ BEFORE.', 'A # @ [WAITS|OPENS] BEFORE YOU.']
OPENING_WEIGHTS = np.array([4, 2, 2, 2, 1.5, .7, .7, .7, .5, .7])
OPENING_WEIGHTS = OPENING_WEIGHTS / OPENING_WEIGHTS.sum()


def sentences(covers=None):
    """{place: [(weight, [every sentence this pattern can make here], pattern)]}. With covers, only patterns about what covers things."""
    out = {}
    for n in NAMES:
        slots, o = dict(THINGS[n]), []
        if covers:
            slots['m'] = covers
        choices = {k: [a for a in slots[k].split('|') if all(w in KNOWN for w in units(a))] for k in 'pslcmo'}
        last = lambda c, k: c.get(k, '').split(' ')[-1]
        for wt, s in PATTERNS:
            if covers and '{m}' not in s:
                continue
            found = set()
            for base in expand(s):
                combos = [{}]
                for k in sorted(set(re.findall(r'\{(\w)\}', base))):
                    combos = [{**c, k: v} for c in combos for v in choices[k]]
                for c in combos:
                    if any(k in c and last(c, k) in SOFT and SOFT_NO.search(base) for k in 'ps'):
                        continue
                    q = re.search(r'ARE (\w+) WITH \{m\}', base)
                    if q and last(c, 'm') not in GOES_WITH[q[1]].split():
                        continue
                    if 'NOT EMPTY' in base and '@' not in base and not any(k in c and last(c, k) in HOLLOW for k in 'ps'):
                        continue
                    x = re.sub(r'\{(\w)\}', lambda m: c[m[1]], base)
                    if x.startswith(('THE THE', 'A A', 'ASHES')) or SILLY.search(x):
                        continue
                    if 'o' in c and 'l' in c and set(units(last(c, 'o'))) & set(units(c['l'])):
                        continue                               # no RAZOR UNDER THE RAZOR
                    if 's' in c and 'l' in c and last(c, 's') in c['l'].split():
                        continue
                    if re.match(r'THERE IS (BONES|DEAD ROSES|DEAD FLOWERS|CHAINS|CARVINGS)', x):
                        x = x.replace('IS', 'ARE', 1)
                    t = units(x)
                    if all(w in KNOWN for w in t):
                        found.add(t)
            if found:
                o.append((float(wt), sorted(found), s))
        out[n] = o
    return out


# ---------------------------------------------------------------- choosing what to show and what to hold back
def choose():
    r = random.Random(11)
    everything = sentences()
    full = set(t for o in everything.values() for _, a, _ in o for t in a)

    def take(o, n):
        s, k, fam = set(), 0, collections.defaultdict(list)
        for x in o:
            fam[FAMILY[x[2]]].append(x)
        names, weights = list(fam), [QUOTA[f] for f in fam]
        while len(s) < n and k < n * 30:
            k += 1
            v = fam[r.choices(names, weights)[0]]
            _, a, _ = r.choices(v, [x[0] for x in v])[0]
            s.add(r.choice(a))
        return sorted(s)

    base = {g: take(everything[g], 250) for g in NAMES}
    adj = {}
    for a, m in COVERS.items():
        some = sentences(m)
        full |= set(t for o in some.values() for _, x, _ in o for t in x)
        for g in NAMES:
            adj[(a, g)] = take(some[g], 14)
    borrowed, described = collections.defaultdict(list), collections.defaultdict(list)
    for l in rows('borrowed.txt'):
        g, _, t = l.split(' | ')
        borrowed[g].append(tuple(t.split()))
    for l in rows('described.txt'):
        a, t = l.split(' | ')
        described[a].append(tuple(t.split()))
    kind = {}
    for o in everything.values():
        for _, a, s in o:
            for t in a:
                kind.setdefault(t, FAMILY[s])
    return dict(base=base, adj=adj, borrowed=dict(borrowed), described=dict(described), full=full, kind=kind)


if os.path.exists(CACHE):
    with open(CACHE, 'rb') as f:
        LINES = pickle.load(f)
else:
    LINES = choose()
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    with open(CACHE, 'wb') as f:
        pickle.dump(LINES, f)

BORROWED = set(t for v in LINES['borrowed'].values() for t in v)
SEEN = set(t for k in ('base', 'adj', 'borrowed', 'described') for v in LINES[k].values() for t in v)
FULL = LINES['full'] | SEEN

_OPS = [[units(e.replace('{P}', 'PREP')) for e in expand(o)] for o in OPENINGS]
_KINDS = list(QUOTA)
_QW = np.array([QUOTA[f] for f in _KINDS]) / sum(QUOTA.values())
_BY_KIND = {g: {f: [t for t in v if LINES['kind'].get(t) == f] for f in QUOTA} for g, v in LINES['base'].items()}


def openings():
    return set(tuple(g['prep'] if y == 'PREP' else y for y in t if with_adj or y != '#')
               for o in _OPS for t in o for g in PLACES for with_adj in (0, 1))


def room(r, g, a):
    """One room: usually an opening, then one or two lines. g = kind of place, a = kind of adjective (negative for none)."""
    n = NAMES[g]
    an = ADJECTIVES[a]['name'] if 0 <= a < len(ADJECTIVES) else None
    one = lambda v: v[r.randint(len(v))]
    lines = []
    for i in range(1 if r.rand() < .15 else 2):
        q = r.rand()
        if an and i == 0 and q < .4 and (an, n) in LINES['adj']:
            lines.append(one(LINES['adj'][(an, n)]))
        elif an and q > .86 and LINES['described'].get(an):
            lines.append(one(LINES['described'][an]))
        elif q > .88 and LINES['borrowed'].get(n) and not (an and i == 0):
            lines.append(one(LINES['borrowed'][n]))
        else:
            lines.append(one(_BY_KIND[n][_KINDS[r.choice(len(_KINDS), p=_QW)]] or LINES['base'][n]))
    lines = list(dict.fromkeys(lines[i] for i in r.permutation(len(lines))))
    s = []
    if r.rand() < .82:
        o = _OPS[r.choice(len(_OPS), p=OPENING_WEIGHTS)]
        s = [PLACES[g]['prep'] if y == 'PREP' else y for y in o[r.randint(len(o))] if a >= 0 or y != '#']
    for t in lines:
        s += t
    return s if len(s) <= 36 else room(r, g, a)


def doc(r, g=None, a=None):
    """A training example as numbers: [adjective] place | words... END"""
    g = r.randint(len(NAMES)) if g is None else g
    a = r.randint(-10, len(ADJECTIVES) + 1) if a is None else a    # the last one is "an adjective it does not know"
    s = room(r, g, a)
    head = ([ID[A_TOK[a]] if a < len(ADJECTIVES) else ID['a:?']] if a >= 0 else []) + [ID[P_TOK[g]], ID['|']]
    return np.array(head + [ID[y] for y in s] + [0], np.int32)


if __name__ == '__main__':
    print(f'{len(SEEN):,} lines to show, {len(FULL - SEEN):,} held back, {len(WORDS)} words')
    r = np.random.RandomState(0)
    for _ in range(12):
        x = list(doc(r))
        j = x.index(2)
        print('  ', ' '.join(VOCAB[i] for i in x[:j]), '|', show([VOCAB[i] for i in x[j+1:-1]]))
