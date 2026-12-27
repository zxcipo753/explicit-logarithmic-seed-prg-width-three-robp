#!/usr/bin/env python3
"""Exact finite checks for the ordered width-three generator. Python 3.8+.
The proof is analytic. Finite enumerations are deliberately identified by scope.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product, permutations, combinations
from math import factorial, comb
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
    from math import prod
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


if __name__ == "__main__":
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
    print("PASS")

