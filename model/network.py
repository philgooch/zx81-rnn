"""A GRU that picks one of 390 whole words (and marks) at a time, trained to survive having its weights cut to 2 and 4 bits.

    h' = h + z*(n - h)          60 units
    z = sigmoid(Uz h + Wz e + bz),  r = sigmoid(Ur h + Wr e + br),  n = tanh(r * Un h + Wn e + bn)
    e = word + place + adjective                16 numbers each, from one shared table
    scores = table . (P h) + word bias

21,632 weights: U and W have 4 levels (2 bits), the word table and P have 16 (4 bits).
"""
import os, time
from functools import partial
import numpy as np
os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
import jax, jax.numpy as jnp
import corpus as C

H, E = 60, 16
LEVELS = dict(R=4, E=16, P=16)
BAN = np.zeros(len(C.VOCAB), np.float32)
BAN[[1, 2]] = -30                                              # never say UNK or |
BAN[C.NOUT:] = -30                                             # ...or the names of kinds of place


def straight(x):                                               # round, but let the gradient straight through
    return x + jax.lax.stop_gradient(jnp.round(x) - x)


def steps(x, k, on=True):                                      # keep k steps per unit, as the Z80 does
    return straight(x * k) / k if on else x


def levels(w, s, n):
    """Squash w to n evenly spaced odd levels of a learned size s (LSQ)."""
    f = 1 / np.sqrt(w.size * n / 2.)
    s = jnp.abs(s) + 1e-6
    s = s * f + jax.lax.stop_gradient(s * (1 - f))
    return (straight(jnp.clip(w / s, -n / 2 + .01, n / 2 - .01) - .5) + .5) * s


def init(h, e, seed):
    r = np.random.RandomState(seed)
    n = lambda *s, k: jnp.array(r.randn(*s) * k, jnp.float32)
    v = len(C.VOCAB)
    return dict(R=n(3*h, h + e, k=.8 / np.sqrt(h)), b=jnp.zeros(3*h).at[:h].set(-.5), Em=n(v, e, k=.6),
                Pj=n(e, h, k=1 / np.sqrt(h)), ob=jnp.zeros(v))


def add_scales(p):
    """Starting sizes for the levels, before the squashed part of training."""
    p, h = dict(p), p['Pj'].shape[1]
    k = lambda n: (4 / n) ** .8
    p['sU'] = jnp.array([jnp.abs(p['R'][i*h:(i+1)*h, :h]).mean() for i in range(3)]) * k(LEVELS['R'])
    p['sW'] = jnp.array([jnp.abs(p['R'][i*h:(i+1)*h, h:]).mean() for i in range(3)]) * k(LEVELS['R'])
    p['sE'] = jnp.abs(p['Em']).mean() * k(LEVELS['E'])
    p['sP'] = jnp.abs(p['Pj']).mean() * k(LEVELS['P'])
    return p


def weights(p, squash):
    """The weights the network actually runs with."""
    h = p['Pj'].shape[1]
    U, W, Em, Pj, b, ob = p['R'][:, :h], p['R'][:, h:], p['Em'], p['Pj'], p['b'], p['ob']
    if squash:
        U = jnp.concatenate([levels(U[i*h:(i+1)*h], p['sU'][i], LEVELS['R']) for i in range(3)])
        W = jnp.concatenate([levels(W[i*h:(i+1)*h], p['sW'][i], LEVELS['R']) for i in range(3)])
        Em, Pj = levels(Em, p['sE'], LEVELS['E']), levels(Pj, p['sP'], LEVELS['P'])
        b = steps(b, 16)
        so = jnp.abs(jax.lax.stop_gradient(ob[:C.NOUT])).max() / 7
        ob = straight(ob / so) * so
    return dict(U=U.T, W=W.T, Em=Em, Pj=Pj.T, b=b, ob=ob)


def cell(w, h, e, q):
    n = w['U'].shape[0]
    u = h @ w['U']
    z = steps(jax.nn.sigmoid(u[:, :n] + e[:, :n]), 128, q)
    r = steps(jax.nn.sigmoid(u[:, n:2*n] + e[:, n:2*n]), 128, q)
    c = steps(jnp.tanh(r * u[:, 2*n:] + e[:, 2*n:]), 127, q)
    return steps(h + z * (c - h), 127, q)


def scores(w, h, q):
    return steps(h @ w['Pj'], 16, q) @ w['Em'].T + w['ob'] + BAN


def run(w, XC, q):
    X, ctx = XC
    e = (w['Em'][X] + (w['Em'][ctx] * (ctx != 2)[..., None]).sum(0)) @ w['W'] + w['b']
    f = lambda h, e: (lambda h2: (h2, h2))(cell(w, h, e, q))
    _, hs = jax.lax.scan(f, jnp.zeros((X.shape[1], w['U'].shape[0])), e)
    return scores(w, hs, q)


# ---------------------------------------------------------------- training
def pad(docs, L=42):
    X, M = np.zeros((L, len(docs)), np.int32), np.zeros((L, len(docs)), np.float32)
    ctx = np.full((2, len(docs)), 2, np.int32)
    for i, x in enumerate(docs):
        j = list(x).index(2)
        ctx[:j, i] = x[:j][::-1]
        x = x[j:]
        X[:len(x), i] = x
        M[1:len(x), i] = 1
    return (X[:-1], ctx), X[1:], M[1:]


def loss(p, X, Y, M, S, q):                                    # S = a teacher's opinion, if there is one
    l = jax.nn.log_softmax(run(weights(p, q), X, q))
    n = -jnp.take_along_axis(l, Y[..., None], -1)[..., 0]
    k = n if S is None else -(S * l).sum(-1)
    return (k * M).sum() / M.sum(), (n * M).sum() / M.sum()


@partial(jax.jit, static_argnums=(7,))
def update(p, a, b, X, Y, M, S, q, lr, i):
    (_, l), g = jax.value_and_grad(loss, has_aux=True)(p, X, Y, M, S, q)
    n = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree.leaves(g)))
    g = jax.tree.map(lambda x: x * jnp.minimum(1, 1 / n), g)
    a = jax.tree.map(lambda a, g: .9 * a + .1 * g, a, g)
    b = jax.tree.map(lambda b, g: .999 * b + .001 * g * g, b, g)
    p = jax.tree.map(lambda p, a, b: p - lr * (a / (1 - .9 ** i)) / (jnp.sqrt(b / (1 - .999 ** i)) + 1e-8), p, a, b)
    return p, a, b, l


def train(p, docs, n, lr, squash, tag, teacher=None, seed=0, batch=96):
    a = b = jax.tree.map(jnp.zeros_like, p)
    r, L, t0 = np.random.RandomState(seed), [], time.time()
    opinion = jax.jit(lambda X: jax.nn.softmax(run(weights(teacher, False), X, False)))
    for i in range(1, n + 1):
        X, Y, M = pad([docs[j] for j in r.randint(0, len(docs), batch)])
        S = opinion(X) if teacher is not None else None
        rate = lr * min(1, i / 200) * (.01 + .99 * .5 * (1 + np.cos(np.pi * i / n)))
        p, a, b, l = update(p, a, b, X, Y, M, S, squash, rate, i)
        L.append(l)
        if i % max(1, n // 8) == 0:
            print(f'{tag} {i}/{n}  {np.mean([float(x) for x in L[-300:]]) / np.log(2):.3f} bits a word  {time.time() - t0:.0f}s', flush=True)
    return p


def test_bits(p, squash):
    """Bits a word on rooms it was not trained on."""
    docs = [C.doc(np.random.RandomState(5000 + i)) for i in range(1500)]
    return np.mean([float(loss(p, *pad(docs[i:i+500]), None, squash)[1]) for i in range(0, 1500, 500)]) / np.log(2)


# ---------------------------------------------------------------- writing
DOT, START = C.ID['.'], .15


@jax.jit
def _write(w, ctx, noadj, key, T, cut):
    c = (w['Em'][ctx] * (ctx != 2)[..., None]).sum(0)

    def s(st, k):
        h, x, done = st
        h = cell(w, h, (w['Em'][x] + c) @ w['W'] + w['b'], True)
        l = scores(w, h, True).at[:, C.ID['#']].add(-50 * noadj)
        d = (l - l.max(1, keepdims=True)) / T
        # Words much less likely than the favourite are dropped, but less strictly at the start of a sentence:
        # otherwise it never dares to begin with AT NIGHT, EVERY or DO NOT.
        limit = jnp.where((x == 2) | (x == DOT), cut * START, cut)[:, None]
        y = jax.random.categorical(k, jnp.where(jnp.exp(d) < limit, -1e9, d))
        y = jnp.where(done, 0, y)
        return (h, y, done | (y == 0)), y
    B = ctx.shape[1]
    return jax.lax.scan(s, (jnp.zeros((B, w['U'].shape[0])), jnp.full(B, 2), jnp.zeros(B, bool)), jax.random.split(key, 40))[1]


def write_rooms(w, n, seed, T=.85, cut=.15):
    """n rooms in random places: [(place, adjective or -1, [word units])]"""
    r = np.random.RandomState(seed)
    A = [C.ID[x] for x in C.A_TOK] + [C.ID['a:?']]
    P = [C.ID[x] for x in C.P_TOK]
    g = r.randint(0, len(P), n)
    a = np.where(r.rand(n) < .55, r.randint(0, len(A), n), -1)
    ctx = np.array([[P[i] for i in g], [A[i] if i >= 0 else 2 for i in a]])
    Y = np.array(_write(w, jnp.array(ctx), jnp.array((a < 0) * 1.), jax.random.PRNGKey(seed), T, cut)).T
    ends = [np.flatnonzero(y == 0) for y in Y]
    return [(int(g[i]), int(a[i]), [C.VOCAB[t] for t in (y[:e[0]] if len(e) else y)]) for i, (y, e) in enumerate(zip(Y, ends))]


def save(p, f):
    os.makedirs(os.path.dirname(os.path.abspath(f)), exist_ok=True)
    np.savez_compressed(f, **{k: np.array(v, np.float32) for k, v in p.items()})


def load(f):
    with np.load(f) as z:
        return {k: jnp.array(z[k]) for k in z.files}
