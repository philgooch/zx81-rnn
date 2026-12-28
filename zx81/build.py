"""Lay out the network, dictionary and tables, assemble, and write build/gothic-four.p

Needs the sjasmplus assembler on your PATH, or its location in SJASMPLUS.
"""
import json, os, shutil, subprocess, sys
import whole as W
from whole import C, np, EQ, PQ, H
from commands import GROUPS, IN_FULL, THINK_FIRST, WANDER
from pfile import pfile

OUT = os.path.join(W.HERE, 'build')
os.makedirs(OUT, exist_ok=True)
PUNCT = {' ': 0, '?': 15, '.': 27, ',': 26, '>': 18, '-': 22, '"': 11, '/': 24}


def zx(t, inverse=False):                                      # text -> ZX81 character codes
    return [128 * inverse + (PUNCT[c] if c in PUNCT else 28 + int(c) if c.isdigit() else ord(c) - 65 + 38) for c in t]


# ---- the dictionary: words by length, five bits a letter
words = sorted((x for x in C.WORDS if x.isalpha()), key=lambda x: (len(x), x))
marks = ['END', '.', ',', '@', '#', '+S']
longest = max(map(len, words))
assert words[0] == 'A' and longest <= 14
bits = ''.join(f'{ord(c) - 65:05b}' for x in words for c in x)
bits += '0' * (-len(bits) % 8)
places = [x for x in C.P_TOK if x != 'p:any'] + ['p:any']
TOKENS = marks + words + ['|'] + places + C.A_TOK + ['a:?']    # the order the Z80 numbers them in
NEW = {x: i for i, x in enumerate(TOKENS)}
OLD = np.array([0] + [C.ID[x] for x in TOKENS[1:]])            # ...and where each is in the network's own order
NOUT = len(marks) + len(words)
assert NOUT % 2 == 1


# ---- words you might type are recognised by a 16-bit code, not kept as letters
def code(t):
    h = 0
    for c in t:
        h = (h * 9 + ord(c) - 65 + 38) & 65535
    return h


typed = sum(GROUPS, []) + list(C.PLACE_OF) + list(C.ADJ_OF)
assert len(set(map(code, typed))) == len(typed), 'two words you can type look the same to it'
assert all(x in C.PLACE_OF for x in WANDER) and len(WANDER) <= 64 and max(map(len, WANDER)) <= 14


def lookup(first, groups):
    o = [first - 256, len(groups)]
    for g in groups:
        o.append(len(g))
        for x in g:
            o += [code(x) & 255, code(x) >> 8]
    return o


by_place = [[x for x in g['words'] if C.PLACE_OF[x] == i] for i, g in enumerate(C.PLACES) if g['name'] != 'any']
by_adj = [[x for x in g['words'] if C.ADJ_OF[x] == i] for i, g in enumerate(C.ADJECTIVES)]


# ---- the weights
def pack2(c):
    q = (c + 3) // 2
    return [int(q[g, r] | q[g+1, r] << 2 | q[g+2, r] << 4 | q[g+3, r] << 6) for g in range(0, len(q), 4) for r in range(q.shape[1])]


em = (EQ[OLD] + 15) // 2
p4 = ((PQ + 15) // 2).reshape(-1)
b16 = np.round(W.w['b'] * 16).astype(int)
bias = sorted(set(W.WORD_BIAS.tolist()))
assert abs(b16).max() < 128 and len(bias) <= 16
which = [bias.index(x) for x in W.WORD_BIAS[OLD[:NOUT]]] + [0]
names = lambda L: [y for x in L for y in [len(x)] + zx(x)]
DATA = [('SIGT', W.SIGMOID), ('TANHT', W.TANH & 255), ('EXPT', W.CHANCE), ('SCALES', W.MU + W.MW), ('BIAS', b16 & 255),
        ('OBT', [x & 255 for x in bias] + [0] * (16 - len(bias))), ('OBIAS', [which[i] | which[i+1] << 4 for i in range(0, NOUT, 2)]),
        ('LENS', [sum(len(x) == i for x in words) for i in range(1, longest + 1)]),
        ('DICT', [int(bits[i:i+8], 2) for i in range(0, len(bits), 8)]),
        ('NOUNS', lookup(NEW[places[0]], by_place)), ('ADJS', lookup(NEW[C.A_TOK[0]], by_adj)),
        ('vowels', zx('AEIOU')), ('s_a', zx('AN')), ('s_the', zx('THE')), ('s_you', zx('YOU')), ('s_go', zx('GO')),
        ('CMDS', lookup(256, GROUPS)), ('DIRS', names(IN_FULL)), ('PLACES', names(WANDER)), ('FORCE', [NEW[x] for x in THINK_FIRST]),
        ('s_are', zx('ARE')), ('s_have', zx('HAVE')),
        ('s_title', zx(' GOTHIC 16K IV  ZX81 NEURAL NET ', True) + [255]),
        ('s_where', zx('WHERE ARE YOU? WHAT DO YOU DO?') + [255]), ('s_foot', zx('OR PRESS NEWLINE TO WANDER') + [255]),
        ('WU', pack2(W.UU)), ('WW', pack2(W.WW)), ('WP', [int(p4[i] | p4[i+1] << 4) for i in range(0, len(p4), 2)]),
        ('EM', [int(em[r, 2*k] | em[r, 2*k+1] << 4) for k in range(8) for r in range(len(TOKENS))])]

CONSTANTS = [('NOUT', NOUT), ('NROW', len(TOKENS)), ('BAR', NEW['|']), ('PG', NEW[places[0]] - 256), ('NPG', len(places)),
             ('NPLACE', len(WANDER)), ('NEXP', W.REACH), ('NEXPS', len(W.CHANCE)), ('MP', W.MP)]
AREAS = [(k, int(n)) for k, n in (x.split(':') for x in """hv:60 ev:16 vv:16 cond:16 logm:88 wbuf:16 typed:2 noun:2 nlen:1 adj:2 alen:1
    wlen:1 pp:2 col:1 penda:1 ntok:1 tok:2 logp:2 spp:2 scol:1 slog:2 cmpp:2 acc:2 shft:1 nper:1 tlim:1 nin:1 mm:1 pu:2 ph:2 zz:1 minp:2
    mwt:2 mrow:1 ntab:1 mcnt:1 mc2:1 mc3:1 dd:8 total:2 chn:1 nsen:1 best:2 seed0:2 busy:1 cur:2 lasth:2 cls:1 need:1 lastp:1
    plbuf:30""".split())] + [('SC', max(2 * NOUT + 2, 32 + 960))]


def layout(start):
    """Work areas straight after the program, with the page-aligned table slotted in. Some share space, as they are never needed at once."""
    o, left, a, table = [], list(AREAS), (start + 1) & ~1, None
    while left:
        gap = -a % 256
        fit = left if table else [x for x in left if x[1] <= gap]
        if not table and (not fit or gap == 0):
            table = a + gap
            a = table + 256
            continue
        x = fit[0] if table else max(fit, key=lambda x: x[1])
        left.remove(x)
        if x[0] == 'SC':
            a += -a & 3
        o.append((x[0], a))
        a += x[1]
    d = dict(o)
    o += [('TAB', table), ('cand', table), ('logb', d['logm'] + 2), ('AU', d['SC']), ('PX', d['SC'] + 32), ('AW', d['SC'] + 360)]
    with open(os.path.join(OUT, 'layout.inc'), 'w') as f:
        f.write(''.join(f'{k:7} equ {v}\n' for k, v in CONSTANTS + o))
    return dict(CONSTANTS + o), a


def assemble():
    path = lambda f: os.path.join(OUT, f)
    tool = os.environ.get('SJASMPLUS', 'sjasmplus')
    if not shutil.which(tool):
        sys.exit('Cannot find the sjasmplus assembler. Put it on your PATH, or set SJASMPLUS to where it is.')
    r = subprocess.run([tool, '--nologo', '-i' + OUT, '--raw=' + path('gothic.bin'),
                        '--sym=' + path('gothic.sym'), os.path.join(W.HERE, 'gothic.asm')], capture_output=True, text=True)
    if r.returncode:
        sys.exit((r.stdout + r.stderr)[:3000])
    with open(path('gothic.sym')) as f:
        return open(path('gothic.bin'), 'rb').read(), {l.split(':')[0]: int(l.split('EQU')[1], 16) for l in f if 'EQU' in l}


if __name__ == '__main__':
    with open(os.path.join(OUT, 'data.inc'), 'w') as f:
        for k, v in DATA:
            f.write(f'{k}:\n' + ''.join('        defb ' + ','.join(str(int(x)) for x in v[i:i+24]) + '\n' for i in range(0, len(v), 24)))
    layout(0x7300)                                             # once to find the program's length, once with the real addresses
    end = 0x4009 + len(pfile(assemble()[0]))
    where, top = layout(end + 16)
    machine, symbols = assemble()
    with open(os.path.join(OUT, 'gothic-four.p'), 'wb') as f:
        f.write(pfile(machine))
    with open(os.path.join(OUT, 'symbols.json'), 'w') as f:
        json.dump(dict(symbols, **where), f)
    size = symbols['codeend'] - 0x4082
    print(f'{size} bytes of code, {len(machine) - size} of data; build/gothic-four.p is {end - 0x4009} bytes, '
          f'and leaves {0x7FF0 - top} for the stack')
