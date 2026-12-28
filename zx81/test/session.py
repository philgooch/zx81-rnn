"""Play the real program on the emulated ZX81 and check every word against speak.py.

    python3 session.py [how many random inputs]        (they come after a fixed list of awkward ones)
"""
import json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import speak as S
from emulator import ZX81
from commands import GROUPS, WANDER

OUT = os.path.join(HERE, '..', 'build')
with open(os.path.join(OUT, 'symbols.json')) as f:
    AT = json.load(f)
AWKWARD = ['OPEN CHEST', 'DARK CELLAR', 'OPEN THE CHEST', 'LOOK UNDER BED', 'GO NORTH', 'N', 'LOOK', 'PUT LAMP IN CHEST', 'KILL HIM',
           'ENTER ANCIENT RUINS', 'OPEN RUSTY DOOR', 'GO TO THE OLD LIBRARY', 'THE CELLAR', 'IN A HAUNTED ABBEY', 'NORTH TOWER', '',
           'RUN AWAY', 'XYZZY', 'LEAVE', 'GO W', 'A', 'THE', 'ABYSS', 'STAIRS', 'SUPERCALIFRAGILISTICEXPIALIDOCIOUS']


def random_input(r):
    deeds, leaving, directions, small, _ = GROUPS
    places, things = list(S.C.PLACE_OF), 'CHEST LAMP PRIEST BOOK COFFIN KEY MIRROR BELL GHOST'.split()
    return r.choice([
        lambda: r.choice(deeds) + r.choice(['', ' ' + r.choice(small)]) + ' ' + r.choice(['', 'THE ', 'MY ']) + r.choice(things),
        lambda: r.choice(deeds), lambda: r.choice(leaving) + ' ' + r.choice(['', 'THE ', 'OLD ']) + r.choice(places),
        lambda: r.choice(['', 'GO ']) + r.choice(directions), lambda: '',
        lambda: r.choice(['', 'THE ']) + r.choice(list(S.C.ADJ_OF)) + ' ' + r.choice(places),
        lambda: ''.join(r.choice('ABCDEFGHIJKLM') for _ in range(9))])()


zx = ZX81(open(os.path.join(OUT, 'gothic-four.p'), 'rb').read())
for _ in range(600):
    zx.run()
    if zx.text()[2].startswith('WHERE'):
        break
else:
    sys.exit('it did not start')
zx.run(10)
top = max(AT['SC'] + 992, AT['TAB'] + 256, AT['plbuf'] + 30, AT['lastp'] + 1)
zx.m[top:0x7FA0] = 0xA5                                        # so we can see how far down the stack comes
r, here, right, words, frames = random.Random(1), '', 0, 0, 0
inputs = AWKWARD + [random_input(r) for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 25)]
for line in inputs:
    S.last_wander[0] = zx.m[AT['lastp']]
    for k in line + '\n':
        zx.press(k)
    while zx.m[AT['busy']]:
        zx.run()
        frames += 1
    zx.run(3)
    typed = zx.text()[3][2:].strip()                           # NEWLINE alone fills in a place; long lines are cut short
    if not line:
        S.last_wander[0] = WANDER.index(typed)
    want, out, here = S.reply(typed, here, zx.word(AT['seed0']))
    got = [zx.word(a) for a in range(AT['logb'], zx.word(AT['logp']), 2)]
    screen = ' '.join(x for x in zx.text()[6:23] if x)
    ok = got == out and screen == want
    right += ok
    words += len(out)
    print('ok ' if ok else 'BAD', f'{line or "(newline)":28}', screen, '' if ok else f'\n    expected: {want}', flush=True)
low = next(a for a in range(top, 0x8000) if zx.m[a] != 0xA5)
print(f'{right} of {len(inputs)} exactly as expected; {low - top} bytes of memory never touched')
zx.save_picture(os.path.join(OUT, 'screen.png'))
sys.exit(right != len(inputs))
