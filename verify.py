#!/usr/bin/env python3
"""Exact finite checks for read-once branching programs. Python 3.8+.

The ordered sampler is executable on small inputs. The unknown-order
experiments use scaled parameters. All asymptotic bounds are analytic.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product, permutations, combinations
from math import factorial, comb, prod
from functools import lru_cache
from random import Random

if not __debug__:
    raise RuntimeError("Run without -O so that the assertions are enabled.")

if hasattr(int, "bit_count"):
    popcount = int.bit_count
else:
    def popcount(x):
        return bin(x).count("1")


M, MASS, K = 1 << 20, 1 << 21, 1 << 32
GLOG = 9 * (2*K+1)
ROUNDS = (1 << 16) * (12+3*GLOG)
C = 1 << 100


def parameters(n):
    assert n >= 1
    L = max(1, (n-1).bit_length())
    d = 46 + (L-1).bit_length()
    m = 2
    while m < (C+10)*L:
        m *= 3
    return L, d, m, ROUNDS


def lengths(n):
    L, d, m, r = parameters(n)
    return n - max(0, (n-7)//4), 4*m+2+4*r*L


def field_mul(x, y, m):
    a = m//2
    mask = (1 << m) | (1 << a) | 1
    z = 0
    while y:
        if y & 1:
            z ^= x
        x <<= 1
        if x >> m:
            x ^= mask
        y >>= 1
    return z


def small_bias(q, m, seed):
    # field words are consecutive, all bit positions are little endian
    x = seed & ((1 << m)-1)
    y = seed >> m
    v, ans = 1, 0
    for i in range(q):
        ans |= (popcount((v & y)) & 1) << i
        v = field_mul(v, x, m)
    return ans


def live_mask(word, d, n):
    on = (1 << d)-1
    return sum(int(((word >> (i*d)) & on) == on) << i for i in range(n))


def walk(z, bits, u, r):
    h = bits//2
    mod = (1 << h)-1
    x, y = z & mod, z >> h
    for _ in range(r):
        v, u = u & 15, u >> 4
        if v < 8:
            continue
        j = 1 if v % 2 == 0 else -1
        if v < 10:
            x = (x+j) & mod
        elif v < 12:
            y = (y+j) & mod
        elif v < 14:
            x = (x+3*j*y) & mod
        else:
            y = (y+3*j*x) & mod
    return x | (y << h)


def perm_bits(L, seed, r):
    if L == 0:
        return seed & 1
    b = 2+4*r*(L-1)
    z = seed & ((1 << b)-1)
    zz = walk(z, b, seed >> b, r)
    return perm_bits(L-1, z, r) | (perm_bits(L-1, zz, r) << (1 << (L-1)))


def main_generator(n, seed, params=None):
    L, d, m, r = params or parameters(n)
    s = 2*m
    mask_seed = seed & ((1 << s)-1)
    x_seed = (seed >> s) & ((1 << s)-1)
    T = live_mask(small_bias(n*d, m, mask_seed), d, n)
    X = small_bias(n, m, x_seed)
    Y = perm_bits(L, seed >> (2*s), r)
    return (X & ~T) | (Y & T)


def finite_generator(n, seed):
    t = max(0, (n-7)//4)
    if not t:
        return seed
    k = t+4
    a = seed & ((1 << k)-1)
    ell = 2*k+t-1
    b = (seed >> k) & ((1 << (k+t-1))-1)
    c = sum((popcount(((b >> j) & a)) & 1) << j for j in range(t))
    return (seed & ((1 << ell)-1)) | (c << ell) | ((seed >> ell) << (ell+t))


def generator(n, seed):
    sf, sm = lengths(n)
    assert seed >= 0 and seed.bit_length() <= min(sf, sm)
    return finite_generator(n, seed) if sf <= sm else main_generator(n, seed)


def check_parameters():
    for n in list(range(1, 513)) + [1 << i for i in (12, 32, 64, 96, 128, 256, 1024, 4096)]:
        L, d, m, r = parameters(n)
        assert (C+10)*L <= m < 3*(C+10)*L and n*d <= 1 << (10*L)
        assert 2**46*L <= 2**d <= 2**47*L
        H, R = 100*L, (1 << 60)*L
        assert R >= 8*1024*(1 << d) and H < (1 << d)//2
        assert 2*K+K*(H+2)+K+1+3*K*(H+1)+3*MASS*R <= (1 << 90)*L
        assert 120+(K+1).bit_length()+2*K*(L+1)+3*K+(1 << 90)*L < C*L
        assert min(lengths(n)) <= (12*(C+10)+4*r+2)*L
        t = max(0, (n-7)//4)
        if t:
            assert 4*t+7 <= n and 4*4 <= 1 << ((t+4)-t)
    assert lengths(1 << 256)[1] < lengths(1 << 256)[0]
    a = M//2-1
    assert (5*a+1)*256*128 < a*a
    assert 18*3*MASS*32 < K
    assert 3*(F(12*MASS, K)+F(24*102*MASS, 1 << 46)+F(1, 1 << 60)) < F(1,32)
    assert F(3,128)+2*(F(1,32)+F(1,512)) == F(23,256) < F(1,4)
    assert F(2*32*4,1 << 16) < F(1,100) and 8*F(1,32) < F(98,100)
    print("seed ledger (n, chosen length, main length)")
    for n in (11, 19, 31, 256, 4096, 2**128, 2**256):
        print(n, min(lengths(n)), lengths(n)[1])


def compose(f, h):
    return tuple(h[j] for j in f)


def det(a):
    if len(a) == 1:
        return a[0][0]
    return sum((-1)**j * x * det([u[:j]+u[j+1:] for u in a[1:]])
               for j, x in enumerate(a[0]) if x)


def exhaustive_layers(w):
    """All pairs of deterministic transitions, including coincident maps."""
    S = tuple(range(w))
    fs = list(product(S, repeat=w))
    size = {f: len(set(f)) for f in fs}
    ps = list(combinations(S, 2))
    pairs = {f: {(i,j) for i,j in ps if f[i] != f[j]} for f in fs}
    stats = Counter()
    # Suffix-output column labels. The two children give each current state
    # one of four 2-bit codes. Check every possible final Boolean coding.
    labels = list(product((0,1), repeat=w))
    sigs = {f: [compose(f, c) for c in labels] for f in fs}
    min_units = Counter()
    for f in fs:
        for h in fs:
            A = [tuple(int(x==i)+int(y==i) for i in S) for x,y in zip(f,h)]
            determinant = abs(det(A))
            assert determinant <= (1 << (w-1)) or f == h and size[f] == w
            assert (determinant == (1 << w)) == (f == h and size[f] == w)
            # Twice the Dobrushin coefficient for the averaged matrix.
            dis = any(not {f[i],h[i]}.intersection((f[j],h[j])) for i,j in ps)
            tau = max(sum(abs(x-y) for x,y in zip(A[i],A[j])) for i,j in ps)
            assert tau in (0,2,4) and (tau==4)==dis
            stats[(size[f],size[h])] += 1
            min_units[(determinant,tau)] += 1
            if w == 3 and size[f]==size[h]==2:
                missing = next(iter(set(S)-set(f)))
                forbidden = next(i for i in S if h.count(h[i]) == 1)
                assert (len(set(compose(f,h))) == 1) == (missing == forbidden)
            survive = pairs[f] & pairs[h]
            for a,b in zip(sigs[f],sigs[h]):
                codes = [(x << 1)+y for x,y in zip(a,b)]
                seen = set(codes)
                active = {x for x in seen if x^3 in seen}
                assert len(active)%2==0 and len(active) <= w-(w%2)
                if len(active)==4:
                    assert w==4
                for i,j in ps:
                    if codes[i]^codes[j] == 3:
                        assert (i,j) in survive
    assert sum(stats.values()) == w**(2*w)
    if w == 4:
        pair = [(0,1,2,3),(2,3,0,1)]
        end = [(0,1,0,1),(0,1,1,0)]
        truth = []
        for a,b in product(range(2), repeat=2):
            v = compose(pair[a],end[b])[:2]
            assert v==(a*b,1-a*b)
            truth.append(v[0])
        assert sum(truth)%2==1
    print("layers",w,sum(stats.values()),"determinant/TV bins",sorted(min_units.items()))


def permutation_lemmas():
    I = (0,1,2)
    group = list(permutations(I))
    trans = [f for f in group if sum(i==x for i,x in enumerate(f))==1]
    # Finite closure of (support, previous unit, compressed count) until full.
    work = [(frozenset([i]),None,0) for i in I]
    seen = set(work)
    while work:
        A, last, k = work.pop()
        assert k<=3
        for f in group:
            B = A | {f[x] for x in A}
            if len(B)==len(A):
                assert {f[x] for x in A}==set(A)
            if len(B)==3 or f==I:
                continue
            key = B, f, k+int(not(f==last and f in trans))
            if key not in seen:
                work.append(key)
                seen.add(key)
    # Exact count vectors, not just supports. Check all actual words to depth 14.
    layer = {(1,0,0)}
    for d in range(1,15):
        layer = {tuple(a[i]+a[f[i]] for i in I) for a in layer for f in group}
        assert all(4*x >= 1 << d for a in layer for x in a if x)
    # On the sum-zero plane, use the basis (1,0,-1),(0,1,-1).
    # Check average pair contraction as a rational PSD inequality.
    def mv(v, f):
        return tuple(v[f.index(i)] for i in I)
    def avg(v, f):
        return tuple((x+y)/2 for x,y in zip(v,mv(v,f)))
    def norm(v):
        return sum(x*x for x in v)
    for f,h in product(group[1:],repeat=2):
        if f==h and f in trans:
            continue
        for live_first in (False,True):
            def Q(i,j):
                v = (F(i),F(j),F(-i-j))
                outs = [avg(v,f)] if live_first else [v,mv(v,f)]
                if f not in trans:
                    outs = [avg(v,f)]
                    # designate first bit, the subsequent unit cannot expand.
                    e = norm(outs[0])
                else:
                    e = sum(norm(avg(o,h)) for o in outs)/len(outs)
                return F(3,4)*norm(v)-e
            x,y = Q(1,0),Q(0,1)
            assert min(x,y)>=0 and 4*x*y >= (Q(1,1)-x-y)**2
    for bits in (2,4,6,8,10):
        for j in range(16):
            z = [walk(i,bits,j,1) for i in range(1 << bits)]
            assert len(set(z))==1 << bits
            assert all(walk(u,bits,j^1,1)==i for i,u in enumerate(z))
        size = 1 << (bits//2)
        imgs = set()
        for x,y in product(range(-size//2,size//2),repeat=2):
            if 10*max(abs(x),abs(y))>=size or (x,y)==(0,0):
                continue
            for s in (-1,1):
                u = (x,y+s*3*x) if abs(x)>=abs(y) else (x+s*3*y,y)
                assert u not in imgs and max(map(abs,u)) < size//2
                imgs.add(u)
    print("permutation support closure",len(seen),"count vectors at depth 14",len(layer),
          "pair contractions and seed graphs passed")



def adversaries(n):
    for w in (3,4):
        I = tuple(range(w))
        rot = tuple((i+1)%w for i in I)
        swap = (1,0)+I[2:]
        yield f"mod{w}", [(I,rot)]*n
        yield f"S{w}-Cayley", [(I, rot if i%5 in (0,2) else swap) for i in range(n)]
        yield f"absorbing-oscillating{w}", [
            (I,swap) if i < n//2 else
            ((1,0)+I[2:],(0,2)+I[2:]) if i%4==0 else
            ((0,1)+I[2:],swap) for i in range(n)]
    # OR of disjoint ANDs with different lengths, including a last shorter term.
    tr = []
    for i in range(n):
        if i%4==3 or i==n-1:
            tr.append(((0,0,2),(2,0,2)))
        else:
            tr.append(((1,1,2),(0,1,2)))
    yield "tribes3", tr
    # OR over groups of AND over pairs of ORs (short last clauses allowed).
    # 0 searching, 1 current OR succeeded, 2 AND failed, 3 accepted.
    tr4 = []
    for i in range(n):
        if i==n-1 or i%6==5:
            tr4.append(((0,3,0,3),(3,3,0,3)))
        elif i%2==1:
            tr4.append(((2,0,2,3),(0,0,2,3)))
        else:
            tr4.append(((0,1,2,3),(1,1,2,3)))
    yield "nested-tribes4",tr4
    yield "two-track-inner-product4", [((0,1,2,3),(2,3,0,1)) if i%2==0 else
                                      ((0,1,0,1),(0,1,1,0)) for i in range(n)]
    yield "parity-tribes4", [((0,1,2,3),(1,0,2,3)) if i%3!=2 and i!=n-1 else
                             ((0,3,0,3),(3,0,0,3)) if i%9==8 or i==n-1 else
                             ((2,0,2,3),(0,2,2,3)) for i in range(n)]
    yield "alternating3", [((0,1,2),(0,1,1)) if i%4==0 else
                            ((0,2,1),(2,0,1)) if i%4==2 else
                            ((0,1,2),(1,0,2)) for i in range(n)]
    # Reads all the way to the last output, storing the first bit and
    # accepting on agreement with the last. Sensitive to repeated seeds.
    yield "endpoints3", [((0,0,0),(1,1,1))]+[((0,1,2),(0,1,2))]*(n-2)+[((1,0,0),(0,1,0))]


def simulate(P, x, start=0):
    s = start
    for i,layer in enumerate(P):
        s = layer[(x >> i)&1][s]
    return s


def uniform_dp(P):
    w = len(P[0][0])
    hist = [1]+[0]*(w-1)
    for layer in P:
        out = [0]*w
        for f in layer:
            for i,h in enumerate(hist):
                out[f[i]] += h
        hist = out
    return hist


def tv(a,b):
    # exact maximum over all terminal accepting sets
    A, B = sum(a), sum(b)
    return F(sum(abs(x*B-y*A) for x,y in zip(a,b)),2*A*B)


def subcube_structure(P, start, col, rng):
    """Brute-force all inputs. No use of the hole rule or of the analytic parity formula."""
    n = len(P)
    reset0 = (start,(start+1)%3,start)
    A = [(reset0,reset0)]+P+[(col,col)]
    rank = [tuple(len(set(f)) for f in L) for L in A]
    slots = [i for i,r in enumerate(rank) if min(r)<3]
    m = len(slots)
    q = 1 << n
    # danger[e] is a UNION over all realizing endpoint labels.
    # Each word contributes to exactly one label tuple for a given interval.
    # A fixed witness keeps a single tuple and all successful internal paths.
    danger = Counter()
    by_label = defaultdict(Counter)
    # Each stored gap uses the literal product from its left output through
    # the right reset and the literal left image set.
    traces = []
    for x in range(q):
        bits = [(x << 1 >> i)&1 for i in range(n+2)]
        seq = [z[b] for z,b in zip(A,bits)]
        chosen = [j for j,i in enumerate(slots) if rank[i][bits[i]]<3]
        gaps = []
        for j in chosen:
            if len(set(seq[slots[j]]))==1:
                danger[(j,j)] += 1
                by_label[j,j][(bits[slots[j]],)] += 1
        for i,j in zip(chosen,chosen[1:]):
            a,b = slots[i],slots[j]
            f = (0,1,2)
            for l in range(a+1,b+1):
                f = compose(f,seq[l])
            s = tuple(sorted(set(seq[a])))
            if len(s)==len(set(seq[b]))==2 and f[s[0]]==f[s[1]]:
                danger[(i,j)]+=1
                by_label[i,j][(bits[a], bits[b])] += 1
            gaps.append((i,j,s,f))
        traces.append((bits,gaps))
    markers = {e for e in danger if not any(e!=z and e[0]<=z[0] and z[1]<=e[1] for z in danger)}
    def weight(e):
        return F(1, 1 << max(0,e[1]-e[0]-1))
    mass = sum(map(weight,markers),F(0))
    probabilities = {}
    for e in sorted(markers):
        counts = by_label[e]
        assert sum(counts.values()) == danger[e]
        union = F(danger[e], q)
        # Test every feasible fixed choice, including the lexicographically
        # first one selected here for a deterministic witness.
        for count in counts.values():
            assert weight(e)/16 <= F(count, q) <= union <= weight(e)
        probabilities[e] = (F(counts[min(counts)], q), union, weight(e))
    assert len(markers)==len({e[0] for e in markers})==len({e[1] for e in markers})
    possible = {(i,j) for i,j in combinations(range(m),2)
                if any(i<=a and b<=j for a,b in markers)
                and all(3 in rank[slots[t]] for t in range(i+1,j))}
    assert sum(map(weight,possible))<=6*mass
    # Independently solve for affine extensions on every clean subinterval.
    bases = defaultdict(dict)
    def insert(key,x,v):
        D = bases[key]
        row = (1 << (n+1)) | (x << 1) | v
        while row>1:
            i = row.bit_length()
            if i not in D:
                D[i] = row
                return
            row ^= D[i]
        assert row==0
    exceptional = []
    for x,(bits,gaps) in enumerate(traces):
        bad = tuple((i,j) for i,j,s,f in gaps if (i,j) in possible)
        exceptional.append(bad)
        for e,(i,j,s,f) in enumerate(gaps):
            if (i,j) in possible:
                continue
            assert len(s)==2
            u,v = s
            for a,b,ss,h in gaps[e:]:
                if (a,b) in possible:
                    break
                u,v = h[u],h[v]
                assert u!=v
                lo,hi = slots[i], slots[b]
                interior = x & ((1 << (hi-1))-1) & ~((1 << lo)-1)
                insert((i,b,bits[lo],bits[hi]),interior,int(u>v))
    nonzero_sixth = False
    for k in range(1, min(7, m)):
        moment = F(sum(comb(len(z),k) for z in exceptional),q)
        assert moment <= (6*mass)**k/factorial(k)
        if k == 6 and moment:
            nonzero_sixth = True
    # Test successful restrictions against every possible filling.
    for _ in range(15):
        z,T = rng.randrange(q),rng.randrange(q)
        candidates = [(i,j) for i,j in possible if all(
            (T & (1 << (slots[l]-1))) or rank[slots[l]][(z >> (slots[l]-1))&1]==3
            for l in range(i+1,j))]
        if any((T << 1) & (1 << slots[l]) for i,j in candidates for l in range(i,j+1)):
            continue
        for x in range(q):
            if not ((x^z) & ~T):
                assert exceptional[x]==exceptional[z]
    return len(bases), probabilities, nonzero_sixth


def witness_examples():
    rng = Random(2718)
    ident = (0,1,2)
    # The missing state must travel 2 -> 1 -> 0. Both optional endpoints
    # and both transpositions are forced. No artificial endpoint is charged.
    tight = [((0,1,1),ident), (ident,(0,2,1)),
             (ident,(1,0,2)), ((1,0,0),ident)]
    _, tests, _ = subcube_structure(tight, 0, (0,0,1), rng)
    fixed, union, weight = tests[1,2]
    assert fixed == weight/16 == F(1,16) and union == fixed
    # Both labels are constant maps, so their union has twice the mass.
    _, tests, _ = subcube_structure([((0,0,0),(1,1,1))], 0, (0,0,1), rng)
    assert tests[1,1] == (F(1,2), F(1), F(1))
    print("fixed witness = q_I/16 = 1/16; singleton fixed / union = 1/2 / 1")


def structure_tests():
    rng = Random(20261227)
    maps = list(product(range(3),repeat=3))
    ps = list(permutations(range(3)))
    rank2 = [f for f in maps if len(set(f))==2]
    rows = [P for _,P in adversaries(10) if len(P[0][0])==3]
    rows.extend([[(rng.choice(ps),rng.choice(kind)) for kind in
                  rng.choices([ps,rank2,maps],weights=[3,6,1],k=8)] for _ in range(80)])
    rows.extend([[tuple(rng.choices(maps,k=2)) for i in range(7)] for _ in range(50)])
    rows.extend([[(rng.choice(ps),rng.choice(rank2)) for _ in range(9)] for _ in range(20)])
    out = [subcube_structure(P,i%3,tuple(int(a==i%3) for a in range(3)),rng)
           for i,P in enumerate(rows)]
    print("gap tests, programs / clean affine systems / markers",len(rows),
          sum(x for x,y,z in out), sum(len(y) for x,y,z in out))
    sixth = sum(z for x,y,z in out)
    assert sixth > 0
    print("factorial moments through order 6; programs with nonzero order 6:", sixth)
    witness_examples()



def seed_columns(s):
    # Each bit of a Python integer is one seed, including seed zero.
    Q = 1 << s
    assert s>=3
    for i in range(s):
        if i<3:
            yield int.from_bytes(bytes([(170,204,240)[i]])*(Q//8),"little")
        else:
            run = 1 << (i-3)
            yield int.from_bytes((b"\x00"*run+b"\xff"*run)*(Q//(16*run)),"little")


def finite_columns(n):
    sf,sm = lengths(n)
    assert sf<=sm
    bits = list(seed_columns(sf))
    t = max(0,(n-7)//4)
    if not t:
        return bits
    k = t+4
    ans = []
    for j in range(t):
        y = 0
        for i in range(k):
            y ^= bits[i] & bits[k+i+j]
        ans.append(y)
    e = 2*k+t-1
    return bits[:e]+ans+bits[e:]


def bit_parallel(P, columns, allseeds):
    w = len(P[0][0])
    assert len(columns)==len(P)
    states = [allseeds]+[0]*(w-1)
    for (f,h),col in zip(P,columns):
        new = [0]*w
        for j,ss in enumerate(states):
            if not ss:
                continue
            if f[j]==h[j]:
                new[f[j]] |= ss
            else:
                right = ss & col
                new[h[j]] |= right
                new[f[j]] |= ss^right
        states = new
    return [popcount(a) for a in states]


def exact_seeds():
    worst, tests = F(0), 0
    rng = Random(97)
    for n in (11,12,14,15,19,23,27,31):
        s = min(lengths(n))
        Q = 1 << s
        cols = finite_columns(n)
        full = (1 << Q)-1
        idx = list(range(Q)) if s<=12 else [0,1,Q-1]+[rng.randrange(Q) for _ in range(8)]
        for z in idx:
            assert sum(((c >> z)&1) << i for i,c in enumerate(cols)) == generator(n,z)
        errors = {}
        for name,P in adversaries(n):
            h = bit_parallel(P,cols,full)
            u = uniform_dp(P)
            assert sum(h)==Q and sum(u)==1 << n
            if s<=12:
                ref = Counter(simulate(P,generator(n,z)) for z in range(Q))
                assert h==[ref[i] for i in range(len(h))]
            err = tv(u,h)
            assert err <= F(1,4)
            errors[name] = err
            worst = max(worst,err)
            tests += 1
        print("enumeration n / s / seeds / max TV / witness:",n,s,Q,
              max(errors.values()),max(errors,key=errors.get))
        if n==31:
            print("length 31 terminal TVs", {a:str(b) for a,b in errors.items()})
        del cols,full
    print("finite branch total cases / max TV",tests,worst)


def wht(a):
    b = list(a)
    h = 1
    while h<len(b):
        for i in range(0,len(b),2*h):
            for j in range(i,i+h):
                b[j],b[j+h]=b[j]+b[j+h],b[j]-b[j+h]
        h *= 2
    return b


def scaled_test(n, d=2, m=6, r=1):
    """Exact enumeration cartesian product via Walsh orthogonality.
    Uses reduced constants only. Each histogram stores integer multiplicities.
    """
    L = (n-1).bit_length()
    Q = 1 << n
    mask = Q-1
    inputs = [0]*Q
    dead = [0]*Q
    filler = [0]*Q
    for z in range(1 << (2*m)):
        inputs[live_mask(small_bias(n*d,m,z),d,n)] += 1
        dead[small_bias(n,m,z)] += 1
    for z in range(1 << (2+4*r*L)):
        filler[perm_bits(L,z,r)&mask] += 1
    X,Y = wht(dead),wht(filler)
    assert max(map(abs,X[1:]))*(1 << m)<=n*sum(dead)
    spectra,hybrid = [0]*Q,[0]*Q
    for i in range(Q):
        for T,v in enumerate(inputs):
            if v:
                a = v*X[i&~T]
                spectra[i] += a*Y[i&T]
                hybrid[i] += a*(not (i&T))
    total = 1 << (4*m+2+4*r*L)
    z = wht(spectra)
    assert all(v>=0 and v%Q==0 for v in z)
    h = [v//Q for v in z]
    assert sum(h)==total
    z0 = wht(hybrid)
    assert all(v>=0 for v in z0)
    if total <= 1 << 20:
        c = Counter(main_generator(n,s,(L,d,m,r)) for s in range(total))
        assert all(c[i]==h[i] for i in range(Q))
    for name,P in adversaries(n):
        pin,hy = [0]*len(P[0][0]),[0]*len(P[0][0])
        for i in range(Q):
            j = simulate(P,i)
            pin[j]+=h[i]
            hy[j]+=z0[i]
        assert tv(pin,uniform_dp(P))<=F(1,3)
        assert tv(hy,uniform_dp(P))<=F(1,3)
    print("scaled only n / d / m / r / seed tuples / full TV / hybrid TV",
          n,d,m,r,total,tv(h,[1]*Q),tv(z0,[1]*Q))


def long_tests():
    # Size-independent algebraic checks on long adversaries; no seed enumeration.
    # For the actual main construction, Pr(T nonempty)+TV(X,U) bounds full TV
    # and is tiny at these finite lengths. This is never used for Theorem 1.
    for n in (64,257,1024,4096):
        L,d,m,r = parameters(n)
        assert n+(n-1).bit_length()+64 < C*L
        eps = F(n,1 << d)+F(1,1 << 64)
        assert eps<F(1,10**9)
        for name,P in adversaries(n):
            u = uniform_dp(P)
            assert sum(u)==1 << n
            for z in (0,(1 << n)-1,int("10"*(n//2),2)):
                assert u[simulate(P,z)]>0
        print("long DP n / main TV upper bound only", n, eps)


def fourier_tests():
    levels = 0
    for b in (1,2,3,4):
        for k in range(1,8):
            h = k*(1 << b)
            n = b*h
            if n > 16:
                continue
            mask = (1 << b)-1
            P = [(((0,0,2),(2,0,2)) if i%b==b-1 else ((1,1,2),(0,1,2)))
                 for i in range(n)]
            values = [int(any(((x >> (j*b)) & mask)==mask for j in range(h)))
                      for x in range(1 << n)]
            assert values == [int(simulate(P,x)==2) for x in range(1 << n)]
            c = wht(values)
            singletons = [abs(c[s]) for s in range(1 << n)
                          if popcount(s)==k and
                          all(popcount(((s >> (j*b)) & mask))<=1 for j in range(h))]
            assert len(singletons)==comb(h,k)*b**k
            assert set(singletons)=={mask**(h-k)}
            assert F(sum(singletons),1 << n)>=F(b,4)**k
            levels += 1
    for a in range(1,9):
        sign = [1-2*(popcount((x & (x >> 1) & 0x55555555))%2) for x in range(1 << (2*a))]
        assert set(map(abs,wht(sign)))=={1 << a}
        # Equal two rounds, ordered independent pairs, and distinct residuals.
        P = [(((0,0,2),(1,1,2)) if i%2==0 else ((0,2,2),(2,0,2))) for i in range(2*a)]
        assert uniform_dp(P)[0]==1 << a
        def pair_word(x):
            return sum(((x >> i)&1) << (2*i) for i in range(a))
        masks = [pair_word(x) for x in range(1 << a)]
        for x in masks:
            assert all((simulate(P,x | (y << 1))==0)==(x==y) for y in masks)
    # The local mass proof uses z<=1/16 and the degree split at 8 log2(2l).
    assert F(17,32)**8 < F(1,16) and (1 << 11)>1281
    assert 6*3**(32*49) < 1 << 2500
    # e < 11/4, use this stronger certificate to compare to 2^2300.
    assert 6*11**(32*49) < (1 << 2300)*4**(32*49)
    assert (1 << 2300)*16 < 1 << (2400-14)
    print("Walsh: exact Tribes levels",levels,"and paired-bit obstructions up to 16 inputs passed")


def spread_tests():
    for w in (3,4):
        group = list(permutations(range(w)))
        for v in product(range(-2,3),repeat=w):
            def phi(x):
                return sum(abs(a-b) for a,b in combinations(x,2))
            for p in group:
                y = tuple(v[i] for i in p)
                twice = tuple(x+z for x,z in zip(v,y))
                assert 2*phi(v)-phi(twice) >= sum(abs(x-z) for x,z in zip(v,y))
    print("spread descent: all integer vectors in [-2,2]^w and relative permutations, w=3,4")


def obstruction_law():
    # Scaled interpolation tests. Store the binomial masses in integer units
    # 2^(-b*h). Cardinal polynomials at integer sites have integer values here.
    for b, u, a in ((3,128,4),(6,48,2),(5,128,5),(3,1024,1)):
        h = u << b
        den = 1 << (b*h)
        nonzero = (1 << b)-1
        mu = [nonzero**h]
        for j in range(h):
            t,rem = divmod(mu[-1]*(h-j),(j+1)*nonzero)
            assert rem==0
            mu.append(t)
        assert sum(mu)==den
        nu = mu.copy()
        nodes = range(u,u+a+1)
        for r in range(u//2):
            nu[r] = 0
            for i in nodes:
                v = prod(F(r-j,i-j) for j in nodes if i!=j)
                assert v.denominator==1
                nu[i]+=mu[r]*v.numerator
        assert all(0<=x<=2*y for x,y in zip(nu,mu)) and not any(nu[:u//2])
        for j in range(a+1):
            assert sum(x*comb(r,j) for r,x in enumerate(nu))*(1 << (b*j)) == den*comb(h,j)
        # Exact sign biases, averaging a character on s touched clauses via
        # the hypergeometric conditional law of their failed subset.
        for s in range(1,a+4):
            signed = sum(x*sum(comb(r,j)*comb(h-r,s-j)*(-1)**(s-j)*nonzero**j
                          for j in range(s+1)) for r,x in enumerate(nu))
            bias = F(abs(signed),den*comb(h,s)*nonzero**s)
            assert bias <= (0 if s<=a else 2*F(2,1 << b)**s)
        assert (4**u)*mu[0] > 1000*den
        assert 4**u * F(1,256)**(u//2) < F(1,1000)
    for c in (20,32,100,1 << 100):
        b = 4096*(c+1)+1
        assert 4+b.bit_length() < 4*c
        assert (b-1)//1024 > 3*c
    # Exponents only: L <= 3u, so 2^(1-4(C+1)u) <= Delta/2.
    # For all L >= 1, log2 of the rounded sample size is <= 2m.
    assert 4*(C+1)-3*C >= 2
    assert 5+1+2*C <= 2*(C+10)
    assert 32//8 == 4
    print("mask obstruction: interpolation, factorial moments and clause-parity bounds passed")


def ordered_checks():
    check_parameters()
    exhaustive_layers(3)
    exhaustive_layers(4)
    permutation_lemmas()
    structure_tests()
    fourier_tests()
    spread_tests()
    obstruction_law()
    exact_seeds()
    scaled_test(3,d=1,m=2)
    scaled_test(8)
    scaled_test(11)
    long_tests()
    print("PASS ordered checks", flush=True)



# Unknown orders, finite groups and the two obstructions.
rng = Random(0x5EED10E4)
stats = Counter()


def pop(x):
    return bin(x).count("1")


def counter_tv(p, q):
    a, b = sum(p.values()), sum(q.values())
    return F(sum(abs(p[i]*b - q[i]*a) for i in p.keys() | q.keys()), 2*a*b)


def parity(x):
    return pop(x) % 2


def walsh(a):
    a = list(a)
    k = 1
    while k < len(a):
        for i in range(0, len(a), 2*k):
            for j in range(i, i+k):
                a[j], a[j+k] = a[j]+a[j+k], a[j]-a[j+k]
        k *= 2
    return a


class Symmetric:
    """Element 0 is the identity. Matrices act on the right."""
    def __init__(self, w):
        self.perms = tuple(permutations(range(w)))
        ix = {p:i for i,p in enumerate(self.perms)}
        self.M = tuple(tuple(ix[compose(i,j)] for j in self.perms)
                       for i in self.perms)
        self.ids = tuple(range(len(self.M)))
        self.inv = tuple(row.index(0) for row in self.M)
        self.conj = tuple(tuple(self.M[self.M[d][x]][self.inv[d]]
                                for x in self.ids) for d in self.ids)
        self.one = frozenset([0])
        self.full = frozenset(self.ids)

    @lru_cache(maxsize=None)
    def extend(self, h, x):
        if x in h:
            return h
        # Add the whole coset zH after an x-step.
        out, todo = set(h), list(h)
        while todo:
            z = self.M[todo.pop()][x]
            if z not in out:
                for y in h:
                    r = self.M[z][y]
                    assert r not in out
                    out.add(r)
                    todo.append(r)
        return frozenset(out)

    def generated(self, xs):
        h = self.one
        for x in xs:
            h = self.extend(h, x)
        return h

    def brute_closure(self, xs):
        found = {0}
        todo = [0]
        while todo:
            row = self.M[todo.pop()]
            for x in xs:
                if row[x] not in found:
                    found.add(row[x])
                    todo.append(row[x])
        return frozenset(found)

    def normalize(self, choices):
        d, labels = 0, []
        for a,b in choices:
            z = self.M[b][self.inv[a]]
            labels.append(self.conj[d][z])
            d = self.M[d][a]
        return tuple(labels), d

    def evaluate(self, labels, x):
        d = 0
        for i,y in enumerate(labels):
            if x >> i & 1:
                d = self.M[d][y]
        return d

    def marks(self, xs, h):
        # Iterative version of shortest generating prefix recursion:
        # record the indices of strict subgroup growth.
        ids, cur = [], self.one
        for i,y in enumerate(xs):
            if y not in cur:
                ids.append(i)
                cur = self.extend(cur, y)
        assert cur == h and 2**len(ids) <= len(h)
        return tuple(ids)

    def restricted(self, xs, marks, bits):
        trailing, out = 0, []
        for i,y in enumerate(xs):
            if i in marks:
                out.append(self.conj[trailing][y])
            elif bits >> i & 1:
                trailing = self.M[trailing][y]
        return out, trailing

    def split(self, xs, h, u, lo=0):
        """Return ordered leaves (kind, left, right, subgroup, mark lists)."""
        if not xs:
            return []
        if h == self.one:
            assert not any(xs)
            return [('const',lo,lo+len(xs),h,())]
        i, cur, blocks = 0, self.one, []
        for j,y in enumerate(xs,1):
            cur = self.extend(cur,y)
            if cur == h:
                blocks.append((i,j))
                if len(blocks) == u:
                    ms = [tuple(lo+l+r for r in self.marks(xs[l:e],h))
                          for l,e in blocks]
                    return [('mix',lo,lo+len(xs),h,ms)]
                i, cur = j, self.one
        out = []
        for l,e in blocks:
            sub = self.generated(xs[l:e-1])
            assert sub < h
            out.extend(self.split(xs[l:e-1],sub,u,lo+l))
            out.append(('bit',lo+e-1,lo+e,h,()))
        assert cur < h
        out.extend(self.split(xs[i:],cur,u,lo+i))
        return out

    def fixed_law(self, xs, live, x):
        """Count all products after fixing the bits outside 'live' to x."""
        p = Counter({0:1})
        for i,r in enumerate(xs):
            if live >> i & 1:
                q = p.copy()
                for y,a in p.items():
                    q[self.M[y][r]] += a
                p = q
            elif x >> i & 1:
                p = Counter({self.M[y][r]:a for y,a in p.items()})
        return p


def subgroup_checks():
    for w, expected in [(2,2),(3,6),(4,30),(5,156)]:
        G = Symmetric(w)
        pending, seen = [G.one], {G.one}
        while pending:
            h = pending.pop()
            assert G.brute_closure(h) == h
            for x in G.full-h:
                j = G.extend(h,x)
                assert 2*len(h) <= len(j) and j == G.brute_closure([*h,x])
                if j not in seen:
                    pending.append(j)
                    seen.add(j)
                for d in h:
                    assert G.extend(h, G.conj[d][x]) == j
                    stats['subgroup extension and conjugation cases'] += 1
        assert len(seen) == expected
        stats['subgroups of S%d' % w] = len(seen)
        # Check all binary choices for normalization, then arbitrary words.
        for a,b in product(G.ids, repeat=2):
            xs,c = G.normalize([(a,b)])
            assert (c,G.M[xs[0]][c]) == (a,b)
        for _ in range(20):
            choices = [(rng.choice(G.ids),rng.choice(G.ids)) for i in range(8)]
            xs,c = G.normalize(choices)
            for x in range(256):
                d = 0
                for i,p in enumerate(choices):
                    d = G.M[d][p[x>>i&1]]
                assert G.M[G.evaluate(xs,x)][c] == d
                stats['product normalization assignments'] += 1
        if w <= 3:
            for h in seen:
                for k in range(1,len(h)):
                    for z in combinations(h,k):
                        for y in range(1,1 << len(h)):
                            S = {a for j,a in enumerate(h) if y >> j & 1}
                            if 0 in S and G.generated(S) == h:
                                assert len({G.M[a][b] for a in z for b in S}) > k
                                stats['strict support growth cases'] += 1
        # Exhaust complete normalized inputs (any generated subgroup).
        limit = {2:6,3:5,4:3,5:1}[w]
        for n in range(limit+1):
            for xs in product(G.ids, repeat=n):
                check_marks(G,xs)
                stats['exhaustive normalized words'] += 1
        for _ in range(30):
            check_marks(G,tuple(rng.choice(G.ids) for i in range(9)))
            stats['sampled additional marked words'] += 1
        check_mixing_and_split(G,w)
        G.extend.cache_clear()


def check_marks(G,xs):
    h = G.generated(xs)
    marks = G.marks(xs,h)
    other = [i for i in range(len(xs)) if i not in marks]
    for m in range(1 << len(other)):
        bits = sum((m>>j&1)<<i for j,i in enumerate(other))
        labels,tail = G.restricted(xs,marks,bits)
        assert G.brute_closure(labels) == h and tail in h
        # Independent check by literal products on single marked toggles.
        assert G.evaluate(xs,bits) == tail
        for j,i in enumerate(marks):
            assert G.evaluate(xs,bits|(1<<i)) == G.M[labels[j]][tail]
        stats['all unmarked fixings checked'] += 1


def check_mixing_and_split(G,w):
    # Disjoint complete blocks in different frames, with arbitrary fixed bits.
    g,b = len(G.ids), (len(G.ids)-1).bit_length()
    for rep in range(4):
        xs,live = [],0
        for j in range((g-1)*(rep+1)):
            block = []
            while G.generated(block) != G.full:
                block.append(rng.choice(G.ids))
            block.extend(rng.choice(G.ids) for _ in range(3))
            for i in G.marks(block,G.full):
                live |= 1 << (len(xs)+i)
            xs.extend(block)
        p = G.fixed_law(xs, live, rng.getrandbits(len(xs)))
        assert len(p) == g
        assert counter_tv(p,Counter(G.ids)) <= (1-F(1,2**(b*(g-1))))**(rep+1)
        stats['long block convolution trials'] += 1
    # Force examples descending all the way to cyclic subgroups.
    for j in range(72):
        u = 2+j%3
        pool = G.ids if j%2 else (0,1)
        xs = tuple(rng.choice(pool) for _ in range(9)) + (rng.choice(G.ids),)
        leaves = G.split(xs,G.full,u)
        assert len(leaves) <= (2*u+1)**b
        assert [i for _,l,e,_,_ in leaves for i in range(l,e)] == list(range(len(xs)))
        for kind,l,e,h,ms in leaves:
            stats['decomposition '+kind+' leaves'] += 1
            assert G.generated(xs[l:e]) <= h
            if kind != 'mix':
                continue
            assert len(ms) == u and all(len(m) <= b for m in ms)
            marked = [i-l for m in ms for i in m]
            assert len(marked) == len(set(marked))
            live = sum(1 << i for i in marked)
            p = G.fixed_law(xs[l:e],live,rng.getrandbits(e-l))
            assert counter_tv(p,Counter(h)) <= (1-F(1,2**(b*(g-1))))**(u//(g-1))
        for x in range(1 << len(xs)):
            y = 0
            for kind,l,e,h,ms in leaves:
                z = G.evaluate(xs[l:e],x>>l) if kind != 'const' else 0
                y = G.M[y][z]
            assert y == G.evaluate(xs,x)
            stats['leaf recompositions'] += 1
# Tiny fields and an exact implementation of a scaled sampler.


def mul(x,y,poly):
    z = 0
    while y:
        if y & 1:
            z ^= x
        y >>= 1
        x <<= 1
        if x.bit_length() == poly.bit_length():
            x ^= poly
    return z


def peval(coef,x,poly):
    z = 0
    for b in reversed(coef):
        z = mul(z,x,poly) ^ b
    return z


def coord_hash(n,x,poly):
    return tuple(peval(tuple(int(b) for b in bin(i)[2:][::-1]),x,poly)
                 for i in range(n))


def scaled_table(Q=8, k=3, rows=32):
    # For width >= 4 all truth tables on exactly three positions work.
    # Use all distinct truth tables per coordinate set, including ignored bits.
    # Alpha=1/4. Products share denominator base**round.
    r, base = 1 << k, 4 << k
    subs = list(combinations(range(Q),k))
    masks = range(1 << r)
    wt = [pop(f) for f in masks]
    plus = [[1]*len(masks) for _ in subs]
    minus = [[1]*len(masks) for _ in subs]
    old = 2*len(subs)*len(masks)
    # Exact conditional mean differences for the next bit of a test.
    diffs = {}
    for dep in range(k):
        for prefix in range(1 << dep):
            d = []
            for f in masks:
                raw = sum((1 if z >> dep & 1 else -1)*((f>>z)&1)
                          for z in range(r) if z % (1 << dep) == prefix)
                d.append(raw*(1 << (dep+1)))
            diffs[dep,prefix] = d
    def project(x,c):
        return sum(((x >> i)&1)<<j for j,i in enumerate(c))
    result = []
    for _ in range(rows):
        x = 0
        for bit in range(Q):
            diff = 0
            for i,c in enumerate(subs):
                if bit in c:
                    d = diffs[c.index(bit),project(x,c)]
                    diff += sum((p-m)*a for p,m,a in zip(plus[i],minus[i],d))
            if diff < 0:
                x |= 1 << bit
        result.append(x)
        total = 0
        for i,c in enumerate(subs):
            z = project(x,c)
            for f in masks:
                d = r*((f >> z)&1)-wt[f]
                plus[i][f] *= base+d
                minus[i][f] *= base-d
                total += plus[i][f]+minus[i][f]
        assert total <= base*old
        old = total
        stats['greedy rows with nonincreasing potential'] += 1
    worst = F(0)
    for c in subs:
        p = Counter(project(x,c) for x in result)
        dist = counter_tv(p,Counter(range(r)))
        assert dist == max(abs(F(sum(p[j] for j in range(r) if f>>j&1),rows)
                               - F(wt[f],r)) for f in masks)
        worst = max(worst,dist)
    stats['table test entries'] = len(subs)*len(masks)
    print('scaled short-test table: maximum TV on three inputs',worst)
    return result


def short_law(n,rows):
    law = Counter()
    for x in range(8):
        hs = coord_hash(n,x,11)
        for row in rows:
            law[sum(((row>>z)&1)<<j for j,z in enumerate(hs))] += 1
    return law


def thin_law(n):
    poly, Q = 11, 8
    assert all({mul(x,y,poly) for y in range(Q)} == set(range(Q))
               for x in range(1,Q))
    maps = [coord_hash(n,x,poly) for x in range(Q)]
    for i,j in combinations(range(n),2):
        assert sum(a[i]==a[j] for a in maps) <= (i^j).bit_length()-1
    # Uniform coefficients through degree 3. Check all four-point projections.
    image = [tuple(peval(c,x,poly) for x in range(Q))
             for c in product(range(Q),repeat=4)]
    for ids in combinations(range(Q),4):
        assert len({tuple(z[i] for i in ids) for z in image}) == Q**4
        stats['four-point interpolation checks'] += 1
    out = Counter()
    for hs in maps:
        for row in image:
            out[sum((1-(row[x]&1))<<j for j,x in enumerate(hs))] += 1
    assert sum(out.values()) == Q**5
    for i in range(n):
        assert 2*sum(m for t,m in out.items() if t>>i&1) == Q**5
    return out


def restricted(p,t):
    out = Counter()
    for x,c in p.items():
        out[x&t] += c
    return out


def combine(n,masks,dead,fair):
    # Each iteration is a fresh mask and assignment.
    total, out = (1 << n)-1, Counter()
    for t,w in masks.items():
        a = restricted(dead,total^t)
        b = restricted(fair,t)
        for x,c in a.items():
            for y,d in b.items():
                out[x|y] += w*c*d
    assert sum(out.values()) == prod(sum(z.values()) for z in [masks,dead,fair])
    return out


def field_source(n):
    # GF(64), modulus z^6 + z + 1.
    q, poly = 64,67
    assert all({mul(x,y,poly) for y in range(q)} == set(range(q))
               for x in range(1,q))
    p = Counter()
    for x in range(q):
        powers = [1]
        for _ in range(1,n):
            powers.append(mul(powers[-1],x,poly))
        for y in range(q):
            p[sum(parity(y&z)<<i for i,z in enumerate(powers))] += 1
    chars = walsh(p[i] for i in range(1 << n))
    assert max(map(abs,chars[1:])) <= (n-1)*q
    return p


def branch_values(layers):
    y = []
    for x in range(1 << len(layers)):
        s = 0
        for i,opts in enumerate(layers):
            s = opts[(x>>i)&1][s]
        y.append(s)
    return y


def test_scaled():
    n = 6
    rows = scaled_table()
    mask = thin_law(n)
    assignment = short_law(n,rows)
    last = Counter({0:1})
    for _ in range(3):
        last = combine(n,mask,assignment,last)
    assert sum(last.values()) == 2**69
    dead, raw = field_source(n), field_source(2*n)
    outer = Counter()
    for y,k in raw.items():
        outer[sum((((y>>(2*i))&3)==3)<<i for i in range(n))] += k
    prg = combine(n,outer,dead,last)
    assert sum(prg.values()) == 2**93
    # Additional direct check of the nested law on a small support.
    tiny = Counter({0:1,1:2,5:1})
    test = combine(3,tiny,tiny,combine(3,tiny,tiny,Counter({0:1})))
    literal = Counter()
    for t,x,s,y in product(list(tiny.elements()),repeat=4):
        literal[(x & ~t) | (y & t & ~s)] += 1
    assert literal == test
    uniform = Counter(range(1<<n))
    full = counter_tv(prg,uniform)
    print('scaled filler TV and outer TV on all six bits',counter_tv(last,uniform),full)
    assert 0 < full < F(1,3)
    # Standard order layered maps, then permute coordinate labels in every way.
    I = (0,1,2)
    cyc,swap = (1,2,0),(1,0,2)
    layers = [[(I,cyc)]*6, [(I,swap),(I,cyc)]*3,
              [(I,(0,2,2)),(I,cyc),((0,0,1),(1,2,0)),
               ((0,1,1),I),(I,swap),((0,2,2),(1,0,1))]]
    local = Random(1701)
    for _ in range(12):
        layers.append([tuple(tuple(local.randrange(3) for _ in I)
                             for _ in range(2)) for j in range(n)])
    tests = [branch_values(z) for z in layers]
    baseline = [Counter(z) for z in tests]
    worst = F(0)
    G = Symmetric(4)
    perm_choices = [(local.choice(G.ids),local.choice(G.ids)) for _ in range(n)]
    perms = []
    for x in uniform:
        z = 0
        for j,ch in enumerate(perm_choices):
            z = G.M[z][ch[(x>>j)&1]]
        perms.append(z)
    worst_perm = F(0)
    for order in permutations(range(n)):
        ins = [sum(((x>>b)&1)<<j for j,b in enumerate(order)) for x in uniform]
        assert len(set(ins)) == len(ins)
        for z,base in zip(tests,baseline):
            counts = Counter()
            for x,y in enumerate(ins):
                counts[z[y]] += prg[x]
            worst = max(worst,counter_tv(counts,base))
            stats['scaled width-three program/order cases'] += 1
        counts = Counter()
        for x,y in enumerate(ins):
            counts[perms[y]] += last[x]
        worst_perm = max(worst_perm,counter_tv(counts,Counter(perms)))
        stats['scaled S4 orders'] += 1
    assert worst <= full and worst_perm <= counter_tv(last,uniform)
    assert worst == F(64260524579025,2251799813685248)
    assert worst_perm == F(7221470249,68719476736)
    print('maximum tested terminal TV and scaled S4 product TV',worst,worst_perm)


def check_C():
    for k in [2,4,6,8,10]:
        N = 1 << k
        f = [int((pop(x)-k//2)%3==0) for x in range(N)]
        p = Counter()
        for x in range(N):
            if f[x]:
                p[x] += N
            else:
                for y in range(N):
                    p[y] += 1
        assert all(p[x] == N*(1+f[x])-sum(f) for x in range(N))
        spec = walsh(p[x] for x in range(N))
        assert F(max(map(abs,spec[1:])), N**2) <= F(2,3)*F(3,4)**(k//2)
        mu = F(sum(f),N)
        assert mu == F(1,3)*(1+F(2,N))
        bysize = Counter()
        for t in range(N):
            j = pop(t)
            # Count completions by the actual number of ones outside t.
            cnt = [sum(comb(j,i) for i in range(j+1) if (d+i-k//2)%3==0)
                   for d in range(k-j+1)]
            exact = F(sum(p[x]*cnt[pop(x&~t)] for x in range(N)),N*N*(1<<j))-mu
            c1 = F(4,9)*(F(1,4**j)*(1+F(-1,2)**(k-j))/2 - F(1,4**k))
            assert exact == c1 >= 0
            assert exact >= F(1,9*4**j)-F(4,9*4**k)
            bysize[j] += exact
            stats['mod-three resampling masks'] += 1
        for p0 in (F(0),F(1,8),F(1,3),F(1,2),F(3,4),F(1)):
            ans = sum(z*p0**j*(1-p0)**(k-j) for j,z in bysize.items())
            assert ans == F(2,9)*((1-3*p0/4)**k+(F(-1,2)+3*p0/4)**k)-F(4,9*4**k)
            stats['mod-three product thinning rates'] += 1
    assert F(3,4)**4 < F(1,2)


def interpolation(b,u,a,negative=False):
    h = u << b
    q = F(1,2**b)
    mu = [(1-q)**h]
    for i in range(h):
        mu.append(mu[-1]*F(h-i,i+1)*q/(1-q))
    nu = mu.copy()
    nodes = range(u,u+a+1)
    for r in range(u//2):
        nu[r] = F(0)
        for i in nodes:
            nu[i] += mu[r]*prod(F(r-j,i-j) for j in nodes if i!=j)
    if negative:
        assert nu[u+1] < 0
        stats["outside-range negative controls"] += 1
        return
    assert all(0<=x<=2*y for x,y in zip(nu,mu))
    assert sum(nu)==1 and not any(nu[:u//2])
    for j in range(a+1):
        assert sum(comb(i,j)*x for i,x in enumerate(nu)) == comb(h,j)*q**j
    # Hypergeometric conditional parity expectation for any s clauses.
    for s in range(1,min(h,a+6)+1):
        val = sum(z*sum(F(comb(r,j)*comb(h-r,s-j),comb(h,s))*
                         (-q/(1-q))**(s-j) for j in range(s+1))
                  for r,z in enumerate(nu))
        assert val == 0 if s<=a else abs(val)<=2*(2*q)**s
        stats['protected clause parity cases'] += 1
    stats['interpolated binomial laws'] += 1
    return mu,nu


def dyadic_check():
    # A complete, tiny one-group correction, including actual rounding.
    b,u,a,ell = 1,2,1,7
    mu,nu = interpolation(b,u,a)
    h,N = u<<b, 1<<(u<<b)
    raw = F(1,N)
    p = [F(nu[h-pop(x)],comb(h,pop(x))) for x in range(N)]
    assert sum(p)==1
    surplus = [max(z-raw,0) for z in p]
    dist = sum(surplus)
    assert dist == sum(abs(x-y) for x,y in zip(mu,nu))/2
    assert dist > 0
    marginal = Counter()
    cnt_changed = 0
    for y in range(N):
        stay = min(1,N*p[y])
        cdf,partial = [],0
        for z in range(N):
            partial += stay*(z==y)+(1-stay)*surplus[z]/dist
            cdf.append(partial)
        assert partial==1
        for j in range(1<<ell):
            z = next(i for i,bound in enumerate(cdf) if j < bound*(1<<ell))
            assert h-pop(z) >= u//2
            marginal[z] += 1
            cnt_changed += z != y
            stats['coupling grid points'] += 1
    assert F(cnt_changed,N<<ell) <= dist + F(N,1<<ell)
    assert sum(abs(F(marginal[z],N<<ell)-p[z]) for z in range(N)) <= F(N,1<<ell)
    # Literal selector/placement/free-source mixture for one paired group.
    words = Counter()
    for sel,y in product(range(N),repeat=2):
        for z,count in marginal.items():
            t = sum((((v>>i)&1) << (2*i+(((sel>>i)&1)^j)))
                    for j,v in enumerate((z,y)) for i in range(h))
            assert any((t>>(2*i))&3 != 3 for i in range(h))
            words[t] += count
    zspec = walsh(marginal[i] for i in range(N))
    wspec = walsh(words[i] for i in range(N*N))
    for mask in range(1,N*N):
        both,coords = False,0
        for i in range(h):
            pair = (mask>>(2*i))&3
            both |= pair == 3
            coords |= (pair!=0)<<i
        predicted = F(0) if both else F(zspec[coords],zspec[0]*(1<<pop(coords)))
        assert F(wspec[mask],wspec[0])==predicted
        stats['selector parity identities'] += 1


def check_D():
    r,s,t = (0,1,2,2),(0,1,1,3),(0,0,2,3)
    rs,st = compose(r,s),compose(s,t)
    assert tuple(len(set(x)) for x in (r,s,t,rs,st,compose(rs,t))) == (3,3,3,2,2,1)
    assert rs[:2] == (0,1) and compose(rs,rs) == rs
    table = []
    for x,y in product(range(2),repeat=2):
        first = tuple(2*x+(i%2) for i in range(4))
        second = tuple((i%2)^((i//2)*y) for i in range(4))
        z = compose(first,second)
        assert set(z[:2]) == {0,1}
        table.append(z[0])
    assert table == [0,0,0,1] and sum(table)%2 == 1
    for r0 in range(1,7):
        w = walsh((-1)**sum(((x>>(2*j))&3)==3 for j in range(r0))
                  for x in range(1<<(2*r0)))
        assert set(map(abs,w)) == {2**r0}
    for b,u,a in [(2,2,1),(2,8,1),(2,16,1),(3,32,1),(3,64,3),(4,96,4)]:
        interpolation(b,u,a)
    interpolation(2,16,2,negative=True)
    interpolation(3,32,2,negative=True)
    dyadic_check()
    # For sign factors an actual change contributes -2 relative to the raw sign.
    for k in range(1,11):
        for v in range(0,40):
            approx = sum(comb(v,i)*(-2)**i for i in range(k))
            assert abs(approx-(-1)**v) <= 2*3**k*comb(v,k)
            stats['rare-correction truncation cases'] += 1
    # Exact width-four transitions and existence of any repairing live assignment.
    # Two groups, two bit-pairs (clauses of length two) in each group.
    def width4(z):
        # 0 success, 1 group failed, 2 waiting, 3 satisfied.
        state = 2
        for j in range(8):
            if state==2 and (z>>j)&1:
                state = 3
            if j%2:
                if state==2:
                    state = 1
                elif state==3:
                    state = 0 if j%4==3 else 2
                if j%4==3 and state==1:
                    state = 2
        return state==0
    ok = {z for z in range(256) if width4(z)}
    for z in range(256):
        assert (z in ok) == any(all(z&(3<<j) for j in (i,i+2)) for i in (0,4))
        if z in ok:
            continue
        for live in range(256):
            reachable = any(((x^z)&~live)==0 for x in ok)
            assert reachable == ((z|live) in ok)
            stats['adaptive mask cases'] += 1
    # Integer bounds on the constants and exponent slack in the actual regime.
    for C in [20,21,100,1000,1<<100]:
        b = 8192*(C+2)+1
        assert 8 + b.bit_length() < 8*C
        assert (b-1)//1024 >= 5*(C+2)+1
        assert 128*(C+4)//64 > C+1
        b2 = 8192*(2*C+22)+1
        assert 8 + b2.bit_length() < 8*C
    assert F(1,8)-F(1,100) > F(1,9)
    assert F(5,64)<F(1,9)
    # 16 > exp(8/3) via e < 11/4, and the interpolation exponent.
    assert 16**3 > F(11,4)**8
    assert (4096*F(11,4))**100 < F(8,3)**1024


def space_and_joint_checks():
    # Scaled four-by-four search over GF(64), on every pair of columns.
    table_law = field_source(16)
    def good_table(y):
        rows = [y>>(4*i)&15 for i in range(4)]
        return all(counter_tv(Counter(((r>>i)&1)+2*((r>>j)&1) for r in rows),
                      Counter(range(4))) <= F(1,4)
                   for i,j in combinations(range(4),2))
    table = next(y for y in table_law if good_table(y))
    def power(x,i):
        a = 1
        while i:
            if i&1:
                a = mul(a,x,67)
            x = mul(x,x,67)
            i >>= 1
        return a
    def entry(x,y,row,col):
        return parity(power(x,4*row+col)&y)
    for x,y in product(range(64),repeat=2):
        z = sum(entry(x,y,i,j)<<(4*i+j) for i,j in product(range(4),repeat=2))
        if z == table:
            assert good_table(z)
            stats['scaled table entries recomputed by powering'] = 16
            break
    else:
        raise AssertionError("candidate not found")
    # Exact moment comparison on a 2-by-2 subtable, for all Boolean row tests.
    p = field_source(4)
    for truth in range(16):
        def centered(x):
            return 2*((truth>>(x&3)&1) + (truth>>(x>>2)&1))-pop(truth)
        for d in (1,2,4):
            vals = [centered(i)**(2*d) for i in range(16)]
            spec = walsh(vals)
            assert sum(abs(y) for y in spec) <= 16*(4*4)**(2*d)
            gap = abs(F(sum(vals[y]*q for y,q in p.items()),sum(p.values()))
                      - F(sum(vals),16))
            assert gap <= F(3,64)*F(sum(abs(z) for z in spec[1:]),16)
            stats['scaled Walsh moment comparisons'] += 1
    # Overlapping products with intervening fixed permutations and mixed parities.
    G = Symmetric(3)
    local = Random(113)
    for _ in range(18):
        n = 8
        order = local.sample(range(n),n)
        regs = []
        for i in range(4):
            a,b = sorted(local.sample(range(n+1),2))
            regs.append((a,b,[(local.randrange(6),local.randrange(6))
                              for j in range(b-a)]))
        masks = [local.getrandbits(n) for _ in range(5)]
        for x in range(1<<n):
            expected = []
            for a,b,choices in regs:
                d = 0
                for j,(u,v) in enumerate(choices):
                    d = G.M[d][(u,v)[x>>order[a+j]&1]]
                expected.append(d)
            ps = [parity(m&x) for m in masks]
            state, par = [0]*len(regs), [0]*len(masks)
            for j,pos in enumerate(order):
                bit = (x>>pos)&1
                action = [chs[j-a][bit] if a<=j<b else 0 for a,b,chs in regs]
                state = [G.M[r][z] for r,z in zip(state,action)]
                par = [r^(bit&(m>>pos)) for r,m in zip(par,masks)]
            assert state==expected and par==ps
            stats['overlapping direct-product inputs'] += 1


def exponent_checks():
    # Symbolic exponents in the finite-group estimates. Let L=2^ell, R=2^t.
    # Work with log bounds only. Never instantiate a table at these sizes.
    for g in (2,6,24,120,6**9 * 2**12):
        b = (g-1).bit_length()
        J = b*(b+4)
        for a in (1,3,20):
            v = 4*J*(a+2)
            for t in (b*(g-1)+v+64, 10*(b*g+v+64)):
                ell = 2*J*t
                assert 2**b >= g and 2*J*t == ell
                # A complete leaf has at most b*R^(b+2) marks; 2u+1 <= R^(b+4).
                assert b.bit_length() + (b+2)*t <= J*t
                # 1+ceil(log2 F) < Q alpha^2 = 2^(2vt)
                # since k=2^(Jt) and log2 W <= b.
                coeff = 4+J*t+b+g+4*v*t+2*g*b
                assert J*t+coeff.bit_length() < 2*v*t
                # Alternative search: log2 F <= k*coeff, d=4k, log2 d=Jt+2.
                assert coeff+9*(J*t+2)+2 < 8*v*t
                assert (coeff+8*v*t+2).bit_length() <= J*t+3
                # Target one-round error term, margin for h <= 3L and the sum.
                goal = (a+1)*ell + 6
                logD = 2*v+(2*v+1)*v.bit_length()
                assert (5*J-4*v)*t <= -goal
                assert J*t+logD-2*v*t <= -goal
                assert 1-v*t <= -goal
                assert (4*J-4*v)*t <= -goal
                # z=R^2/2. floor(z/(g-1)) >= 2^(2t-2-b).
                assert 2*t-2-b-b*(g-1) >= (goal+J*t+1).bit_length()
                # n R^(-h) <= 2^(-L), and seed h t <= 2L+t <= 3L.
                assert ell > (a*ell+1).bit_length() and t.bit_length() <= ell
                assert 5*3*2 < 2**6
                stats['symbolic finite-group parameter cases'] += 1
    # Sample parameters for the adjustable outer construction.
    M,K,c,tau,r,D = 2**20,2**40,F(1,2**48),F(1,2**100),2**64,2**100
    B,gamma = M+3,F(1,128)
    x = M//2-1
    assert F(256*(5*x+1),x*x) <= gamma
    assert F(36*B,K)<gamma/4 and 720*c*B < gamma/4
    # 4(18B)^K/K! <= 4(54B/K)^K.
    assert 2*54*B<K and K>12
    assert 4*tau<gamma/4 and 16*(M+2)**2*tau<F(1,2)
    assert c*r//16 == c*r/16 and 2*F(1,2**int(c*r/16))<tau*tau/2
    assert D > max(r+1,2+2*(r+32),2*K+8*K+24*K+3*B*r,3)+10
    assert 7*gamma < F(1,3)
    assert F(3,128)+2*(F(1,32)+F(1,512)) == F(23,256)


def check_singleton_labels():
    # A marker at one slot need not mean that the chosen image is a singleton.
    swap = (1, 0, 2)
    reset = ((0, 0, 0), (0, 1, 1))
    for label, expected in enumerate(((0, 0), (0, 1))):
        assert tuple(reset[label][start] for start in (0, swap[0])) == expected
    print("PASS singleton marker with two different image sizes")


def main():
    ordered_checks()
    check_singleton_labels()
    for fn in (subgroup_checks, test_scaled, space_and_joint_checks,
               check_C, check_D, exponent_checks):
        fn()
        print('PASS',fn.__name__,flush=True)
    for k,v in sorted(stats.items()):
        print('  ',k,'=',v)
    print('PASS')


if __name__ == '__main__':
    main()
