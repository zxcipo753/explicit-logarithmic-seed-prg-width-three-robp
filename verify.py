#!/usr/bin/env python3
"""Deterministic finite checks for unknown-order branching programs.

Each suite has private helpers. The tests use small examples or explicit
parameter grids. General error, time and space bounds are proved in the paper.
"""
import gc


def foundations():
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



    main()


def full_transformation():
    """Finite exact checks for the accompanying width-three argument. No inputs."""
    from collections import Counter, defaultdict
    from fractions import Fraction as F
    from functools import lru_cache
    from itertools import product, permutations, combinations
    from math import factorial

    if not __debug__:
        raise SystemExit("Run without -O. Assertions are the checks.")

    I = (0, 1, 2)
    P = (0, 0, 1)
    P1 = (1, 1, 0)
    M = (0, 2, 2)
    J = (2, 0, 0)
    S3 = tuple(permutations(I))
    TR = ((1, 0, 2), (2, 1, 0), (0, 2, 1))
    CYC = ((1, 2, 0), (2, 0, 1))
    tau = (P, P1)
    mu = (M, I)
    nu = (J, I)
    fixed = (P, P)
    def pop(x):
        return bin(x).count("1")

    def sign(x):
        return 1 - 2 * (pop(x) & 1)

    @lru_cache(None)
    def mul(a,b):
        return tuple(b[i] for i in a)

    def rank(a):
        return len(set(a))

    def choice(w,i,x):
        return w[i][(x>>i)&1]

    def action(w,x,l=0,r=None):
        a = I
        for i in range(l,len(w) if r is None else r):
            a = mul(a,choice(w,i,x))
        return a

    def support_bits(x):
        while x:
            yield (x & -x).bit_length()-1
            x &= x-1

    def subs(mask):
        v = mask
        while True:
            yield v
            if not v:
                return
            v = (v-1)&mask

    def active(l,r):
        return (1<<r)-(1<<l)

    def inner_slots(slots,a,b):
        return tuple(i for i in slots if a<i<b)

    def sgnperm(a):
        return -1 if a in TR else 1

    def norm2(v):
        return sum(x*x for x in v.values())

    def add(v,u,s=1):
        for k,b in u.items():
            v[k] += s*b

    def through(v,a):
        out=Counter()
        for t,b in v.items():
            out[mul(t,a)] += b
        return out

    def compact(v):
        return {k:x for k,x in v.items() if x}

    def check_sign_and_pair():
        maps = tuple(product(I,repeat=3))
        r2 = [a for a in maps if rank(a)==2]
        count = 0
        for a,b,p in product(r2,r2,S3):
            h = next(iter(set(I)-set(a)))
            k = next(i for i in I if b.count(b[i])==1)
            assert (p[h]==k)==(rank(mul(mul(a,p),b))==1)
            count+=1
        arrays = positive = 0
        for weights in product(range(4), repeat=6):
            masses = dict(zip(S3,weights))
            dev = {a:3*masses[a]-sum(masses[b] for b in S3
                       if sgnperm(b)==sgnperm(a)) for a in S3}
            mat = {(i,j):sum(w for a,w in dev.items() if a[i]==j)
                   for i in I for j in I}
            for a in S3:
                assert sum(mat[i,a[i]] for i in I)==3*dev[a]
            arrays += 1
            positive += sum(weights) > 0
        assert (arrays, positive) == (4096, 4095)
        # Same 3 by 3 matrix, opposite signs.
        for i,j in product(I,repeat=2):
            assert sum(a[i]==j for a in TR)==sum(a[i]==j for a in (I,)+CYC)==1
        print("PASS reset criterion",count,"weight arrays",arrays,"positive mass",positive)

    class Light:
        """Literal transitions, markers by exhaustive witnesses, and parity extensions."""
        def __init__(self,w):
            self.w=w
            self.n=n=len(w)
            self.slots=tuple(i for i,(a,b) in enumerate(w) if min(rank(a),rank(b))<3)
            assert self.slots[0]==0 and self.slots[-1]==n-1
            assert all(rank(a)==2 and (b==I or rank(b)==2)
                       for a,b in (w[i] for i in self.slots))
            self.optional=sum(1<<i for i in self.slots if w[i][1]==I)
            self.X=range(1<<n)
            self.rr=[tuple(i for i in self.slots if rank(choice(w,i,x))==2)
                     for x in self.X]
            dangerous=set()
            for x,rr in enumerate(self.rr):
                for a,b in zip(rr,rr[1:]):
                    if rank(action(w,x,a,b+1))==1:
                        dangerous.add((a,b))
            self.mark=tuple((a,b) for a,b in sorted(dangerous)
                            if not any(a<=c<d<=b and (a,b)!=(c,d) for c,d in dangerous))
            self.mass=sum((F(1,2**len(inner_slots(self.slots,a,b))) for a,b in self.mark),F())
            assert self.mass<F(1,4)
            self.aff={}
            self.use=Counter()
            self.build_affine()
            self.check_gap_weights()

        def bad(self,a,b):
            return a<0 or b==self.n or any(a<=c<d<=b for c,d in self.mark)

        def check_gap_weights(self):
            total=F()
            self.candidates=[]
            for a,b in combinations((-1,)+self.slots+(self.n,),2):
                if not self.bad(a,b):continue
                inside=sum(1<<i for i in inner_slots(self.slots,a,b))
                if inside & ~self.optional:continue
                total+=F(1,1<<pop(inside))
                self.candidates.append((a,b,inside))
            assert total<=6*self.mass+4

        def build_affine(self):
            for a,b in combinations(self.slots,2):
                domains=defaultdict(dict)
                for x,rr in enumerate(self.rr):
                    if a not in rr or b not in rr:continue
                    seg=rr[rr.index(a):rr.index(b)+1]
                    if any(self.bad(c,d) for c,d in zip(seg,seg[1:])):continue
                    left,right=choice(self.w,a,x),choice(self.w,b,x)
                    q=action(self.w,x,a+1,b+1)
                    start,end=sorted(set(left)),sorted(set(right))
                    values=[q[i] for i in start]
                    assert sorted(values)==end
                    key=(a,b,left,right)
                    s=x&active(a+1,b)
                    u=domains[key].setdefault(s, int(values!=end))
                    assert u==int(values!=end)
                for key,table in domains.items():
                    base=table[0]
                    mask=sum(1<<i for i in range(a+1,b)
                             if table.get(1<<i,base)!=base)
                    for x,y in table.items():
                        assert all((x^(1<<i)) in table for i in support_bits(x))
                        assert y==base^(pop(x&mask)&1)
                    self.aff[key]=(base,mask)
                    self.use['clean_inputs']+=len(table)

        def orient(self,a,b,x):
            if a==b:return I
            l,r=choice(self.w,a,x),choice(self.w,b,x)
            val=self.aff.get((a,b,l,r))
            if val is None:return None
            base,mask=val
            t=base^(pop(mask&x)&1)
            d={v:sorted(set(r))[j^t] for j,v in enumerate(sorted(set(l)))}
            return tuple(d.get(v,0) for v in I)

        def ext(self,i,r,x):
            # Cut i follows i layers. In code resets have zero-based indices.
            rr=self.rr[x]
            rem=[h for h in rr if h>=i]
            later=[h for h in rem if h>=r]
            j=later[0]+1 if later else self.n
            if not rem:return j,action(self.w,x,i,j)
            h=rem[0]
            k=later[0] if later else rem[-1]
            q=self.orient(h,k,x)
            if q is None:return j,None
            return j,mul(mul(action(self.w,x,i,h+1),q),action(self.w,x,k+1,j))

        def cells(self,live,dead):
            anchors=[-1]+[i for i in self.slots if (not self.optional>>i&1)
                           or (not live>>i&1 and not dead>>i&1)]+[self.n]
            # Dead is zero on live positions. Use only information fixed by the restriction.
            ops=[]
            used=0
            stored=0
            def word(a,b):
                nonlocal used
                s=active(a,b)&live
                assert not s&used
                used|=s
                assert all(i not in self.slots or (not (live>>i)&1 and dead>>i&1)
                           for i in range(a,b))
                ops.append(('word',a,b))
            def reset(a):
                nonlocal stored
                if a<self.n:
                    if live>>a&1:stored|=1<<a
                    ops.append(('reset',a))
            j=0
            count=0
            while j<len(anchors)-1:
                a,b=anchors[j:j+2]
                if self.bad(a,b):
                    count+=1
                    start=a+1
                    for h in inner_slots(self.slots,a,b):
                        if live>>h&1:
                            word(start,h)
                            reset(h)
                            start=h+1
                    word(start,b)
                    reset(b)
                    j+=1
                else:
                    k=j+1
                    while k+1<len(anchors) and not self.bad(anchors[k],anchors[k+1]):
                        k+=1
                    b=anchors[k]
                    for h in (a,b):
                        if live>>h&1:stored|=1<<h
                    choices={}
                    for bits in subs(live&((1<<a)|(1<<b))):
                        x=dead|bits
                        key=(a,b,choice(self.w,a,x),choice(self.w,b,x))
                        choices[key]=self.aff[key]
                    assert len(choices)<=4
                    classes=defaultdict(int)
                    for h in support_bits(live&active(a+1,b)):
                        ty=tuple(key for key,(_,mask) in choices.items() if mask>>h&1)
                        if ty:classes[ty]|=1<<h
                    assert len(classes)<=15
                    for mask in classes.values():
                        assert not mask&used
                        used|=mask
                    ops.append(('clean',a,b,choices,classes))
                    self.use['clean_runs']+=1
                    self.use['multi']+=int(len(choices)>1)
                    self.use['split']+=len(classes)
                    j=k
            assert not used&stored
            for bits in subs(live):
                x=dead|bits
                v=I
                for op in ops:
                    if op[0]=='word':
                        v=mul(v,action(self.w,x,op[1],op[2]))
                    elif op[0]=='reset':
                        assert not ((live>>op[1])&1) or (stored>>op[1])&1
                        v=mul(v,choice(self.w,op[1],x))
                    else:
                        _,a,b,choices,classes=op
                        key=(a,b,choice(self.w,a,x),choice(self.w,b,x))
                        base,mask=choices[key]
                        t=base^(pop(mask&dead)&1)
                        for ty,m in classes.items():
                            if key in ty:t^=pop(bits&m)&1
                        start,end=sorted(set(key[2])),sorted(set(key[3]))
                        v=tuple(end[start.index(state)^t] for state in v)
                assert v==action(self.w,x)
                self.use['decoded']+=1
            return count

        def check_cells(self):
            # Uniform mask with p=1/2, all partially assigned words and all completions.
            N=1<<self.n
            moments=Counter()
            for live in self.X:
                for dead in subs((N-1)^live):
                    cnt=self.cells(live,dead)
                    self.use['restrictions']+=1
                    moments[cnt]+=1<<pop(live)
            assert sum(moments.values())==N*N
            mu=sum(F(3,4)**pop(s) for a,b,s in self.candidates)
            for k in range(1,5):
                fall=sum(v*factorial(c)//factorial(c-k)
                         for c,v in moments.items() if c>=k)
                assert F(fall,N*N)<=mu**k
                self.use['positive_moments']+=int(fall>0)

    def tree(n):
        # Each level is a partition, truncating padded leaves.
        size=1<<(n-1).bit_length()
        out=[]
        while size:
            out.append([(l+1,min(l+size,n)) for l in range(0,n,size)])
            size//=2
        return out

    def partition(pr,x,levels):
        rr=pr.rr[x]
        groups={}
        g=0
        for i,h in enumerate(rr):
            if i and pr.bad(rr[i-1],h):g+=1
            groups[h]=g
        label=[next((groups[h] for h in rr if h>=i),g+1) for i in range(pr.n+1)]
        cover=[]
        cuts=set()
        for level in levels:
            for l,r in level:
                if l in cuts or label[l]!=label[r]:continue
                cover.append((l,r))
                for i in range(l,r+1):
                    assert i not in cuts
                    cuts.add(i)
                    j,q=pr.ext(i,r,x)
                    assert q==action(pr.w,x,i,j)
        assert cuts==set(range(1,pr.n+1))
        return cover

    def cross(pr,level_num,level_den):
        # Coefficients at every depth share the common integer scale 2^n.
        w,n=pr.w,pr.n
        N=1<<n
        C={}
        active_paths={0:Counter({I:N})}
        for i,(a,b) in enumerate(w,1):
            nxt={}
            C[i]={}
            for s,v in active_paths.items():
                for take in (0,1):
                    u=through(v,a)
                    add(u,through(v,b),1-2*take)
                    assert all(j%2==0 for j in u.values())
                    u=Counter({k:j//2 for k,j in u.items() if j})
                    to=C[i] if norm2(u)*level_den**2<(level_num*N)**2 else nxt
                    to[s|(take<<(i-1))]=u
            active_paths=nxt
        assert 0 in active_paths
        for i in C:
            C[i]={s:v for s,v in C[i].items() if v}
            for s in C[i]:
                assert s and all(s&((1<<h)-1) not in C[h] for h in range(1,i))
        return C,active_paths

    def check_cross(pr):
        w,n=pr.w,pr.n
        levels=tree(n)
        allint=[t for level in levels for t in level]
        covers=[partition(pr,x,levels) for x in pr.X]
        ex={}
        dep={}
        suffix={}
        for x in pr.X:
            for i in range(1,n+1):
                suffix[i,x]=action(w,x,i)
                for r in range(i,n+1):
                    j,q=pr.ext(i,r,x)
                    assert dep.setdefault((i,r,x>>i),(j,q))==(j,q)
                    ex[i,r,x]=(j,q)
                    if q!=action(w,x,i,j):pr.use['offdomain']+=1
        N=1<<n
        for num,den in ((1,6),(1,8),(1,16)):
            C,cont=cross(pr,num,den)
            pr.use['nonzero_crossings']+=sum(len(d) for d in C.values())
            parseval=sum(norm2(through(v,suffix[i,x]))
                         for i in C for v in C[i].values() for x in pr.X)
            assert parseval+N*sum(norm2(v) for v in cont.values())==N**3
            for i in C:
                for v in C[i].values():
                    direct=sum(norm2(through(v,suffix[i,x])) for x in pr.X)
                    for r in range(i,n+1):
                        alt=sum(norm2(through(v,ex[i,r,x][1])) for x in pr.X
                                if ex[i,r,x][1] is not None)
                        assert alt<=54*direct
                        pr.use['transport']+=1
            for live in (0, N-1, (N-1)&0x55, (N-1)&0xaa,1<<(n//2)):
                lhs=defaultdict(Counter)
                rhs=defaultdict(Counter)
                actual=Counter()
                diag=Counter()
                for x in pr.X:
                    dead=x&~live
                    lhs[dead][action(w,x)]+=N
                    for s,v in cont.items():
                        if not s&live:add(rhs[dead],v,sign(x&s))
                    stops=Counter()
                    for i in C:
                        for s,v in C[i].items():
                            if not s&live:
                                add(stops,through(v,suffix[i,x]),sign(s&x))
                    add(rhs[dead],stops)
                    rows={}
                    for l,r in allint:
                        acc=Counter()
                        for i in range(l,r+1):
                            j,q=ex[i,r,x]
                            if q is None:continue
                            for s,v in C[i].items():
                                if s&live:continue
                                c=through(v,q)
                                diag[l,r]+=norm2(c)
                                add(acc,c,sign(x&s))
                        rows[l,r]=acc
                        actual[l,r]+=norm2(acc)
                    recovered=Counter()
                    for l,r in covers[x]:
                        j=ex[r,r,x][0]
                        add(recovered,through(rows[l,r],action(w,x,j)))
                    assert compact(recovered)==compact(stops)
                    pr.use['dyadic']+=1
                for k in lhs:
                    assert compact(lhs[k])==compact(rhs[k])
                    pr.use['fair_completions']+=1
                for interval in allint:
                    assert actual[interval]==diag[interval]
                    pr.use['orthogonal']+=1
                for level in levels:
                    assert sum(diag[j] for j in level)<=54*N**3

    def check_light():
        q=(M,J)
        f=(P,P1)
        b=(I,TR[1])
        wds=[
             (fixed,mu,mu,mu,fixed),
             (tau,nu,mu,nu,mu,tau),
             (tau,nu,mu,nu,mu,mu),
             (mu,q,b,q,b,q,nu),
             (q,b,q,b,mu,q),
             (tau,mu,nu,mu,nu,mu,nu,tau),
             (fixed,mu,mu,mu,mu,fixed,nu,nu,nu,nu,fixed),
             (tau,mu,mu,mu,mu,q,b,q),
             (mu,q,b,q,b,q,b,mu),
             (tau,mu,nu,mu,nu,tau,mu,nu,mu,nu),
        ]
        total=Counter()
        for idx,w in enumerate(wds):
            pr=Light(w)
            check_cross(pr)
            if len(w)<=8:pr.check_cells()
            total.update(pr.use)
        for k in ('clean_inputs','multi','offdomain','dyadic','nonzero_crossings',
                  'fair_completions','orthogonal','decoded','split','transport'):
            assert total[k]>0, k
        print("PASS light pieces",len(wds),dict(sorted(total.items())))

    def group(letters):
        out={I}
        for a in letters:
            while True:
                new={mul(g,h) for g in out for h in (a,)+tuple(out)}
                if len(new)==len(out):break
                out=new
        return frozenset(out)

    def marks(w):
        H=frozenset([I])
        m=[]
        for i,a in enumerate(w):
            if a not in H:
                H=group(tuple(H)+(a,))
                m.append(i)
        return H,m

    def check_groups():
        mark_cases=0
        subgroups=set()
        for n in range(1,5):
            for w in product(S3,repeat=n):
                H,mm=marks(w)
                assert len(mm)<=2
                subgroups.add(H)
                for x in subs(((1<<n)-1)^sum(1<<i for i in mm)):
                    c=I
                    new=[]
                    for i,g in enumerate(w):
                        if i in mm:
                            inv=tuple(c.index(j) for j in I)
                            new.append(mul(mul(c,g),inv))
                        elif (x>>i)&1:c=mul(c,g)
                    assert group(new)==H
                    mark_cases+=1
        growth=0
        for H in subgroups:
            for a,b in product(H,repeat=2):
                if group((a,b))!=H:continue
                D={I,a,b,mul(a,b)}
                for k in range(1,len(H)):
                    for A in combinations(H,k):
                        assert len({mul(c,d) for c in A for d in D})>k
                        growth+=1
        assert len(subgroups)==6
        print("PASS S3 renormalized marked fixings",mark_cases,"support expansions",growth)

    def check_obstruction():
        cases=0
        for b in range(1,7):
            w=(fixed,)+(mu,)*b+(fixed,)
            for x in range(1<<(b+2)):
                assert (rank(action(w,x))==1)==(x&active(1,b+1)==active(1,b+1))
            for p in (F(0),F(1,8),F(1,2),F(1)):
                prob=F()
                weighted=F()
                for live in range(1<<b):
                    j=pop(live)
                    cnt=sum(1 for x in subs(((1<<b)-1)^live)
                            if (x|live)==(1<<b)-1)
                    val=p**j*(1-p)**(b-j)*F(cnt,1<<(b-j))
                    prob+=val
                    weighted+=val*(1<<j)
                assert prob==((1+p)/2)**b
                assert weighted==((1+3*p)/2)**b
                cases+=1
        masks=0
        for k in range(2,11,2):
            N=1<<k
            values=[int((pop(x)-k//2)%3==0) for x in range(N)]
            mu0=F(sum(values),N)
            walsh=values[:]
            h=1
            while h<N:
                for i in range(0,N,2*h):
                    for j in range(i,i+h):
                        a,b=walsh[j],walsh[j+h]
                        walsh[j],walsh[j+h]=a+b,a-b
                h*=2
            for live in range(N):
                j=pop(live)
                err=F(sum(walsh[s]**2 for s in subs((N-1)^live) if s),N*N)
                exact=F(4,9)*(F(1,4**j)*(1+F(-1,2)**(k-j))/2-F(1,4**k))
                assert err==exact
                if k<=6:
                    literal=sum((1+values[x]-mu0)*values[(x&~live)|y]
                                for x in range(N) for y in subs(live))
                    assert literal/(N*(1<<j))-mu0==err
                masks+=1
        print("PASS repeated-marker mask laws",cases,"modular projections",masks)

    def times(a,b,j,poly):
        p=0
        while b:
            if b&1:p^=a
            b>>=1
            a<<=1
            if a>>j:a^=poly
        return p

    def exact_table():
        # Q=4 words, 4 rows. Test all one- and two-column functions via TV.
        for x in range(256):
            powers=[1]
            for _ in range(15):
                powers.append(times(powers[-1],x,8,0x11b))
            for y in range(256):
                data=sum((pop(y&a)&1)<<i for i,a in enumerate(powers))
                rows=[(data>>(4*i))&15 for i in range(4)]
                for i,j in combinations(range(4),2):
                    bins=Counter(((a>>i)&1)+2*((a>>j)&1) for a in rows)
                    if sum(abs(bins[k]-1) for k in range(4))>2:break
                else:
                    return x,y,rows
        raise AssertionError("no passing toy table")

    def sampler_checks():
        x,y,rows=exact_table()
        n=6
        # Hash binary polynomials on 0,...,5 into GF(4).
        def index(i,a):
            z=0
            for j in (2,1,0):
                z=times(z,a,2,7)^((i>>j)&1)
            return z
        src=Counter()
        for a,row in product(range(4),rows):
            v=sum(((row>>index(i,a))&1)<<i for i in range(n))
            src[v]+=1
        for i,j in combinations(range(n),2):
            nc=sum(index(i,a)==index(j,a) for a in range(4))
            assert nc<=2
            for f in range(16):
                acc=sum(c*((f>>(((v>>i)&1)+2*((v>>j)&1)))&1) for v,c in src.items())
                assert abs(F(acc,16)-F(pop(f),4))<=F(1,4)+F(nc,4)
        # Two literal rounds on the toy parameters.
        full=(1<<n)-1
        freq=Counter()
        for a,b,c,d in product(src,repeat=4):
            val=(a&b)|((full^a)&c&d)
            freq[val]+=src[a]*src[b]*src[c]*src[d]
        assert sum(freq.values())==16**4
        cur={(full,0):1}
        for _ in range(2):
            nxt=Counter()
            for (un,val),wt in cur.items():
                for m,cm in src.items():
                    for d,cd in src.items():
                        nxt[(un&~m,val|(un&m&d))]+=wt*cm*cd
            cur=nxt
        check=Counter()
        for (un,val),wt in cur.items():check[val]+=wt
        assert check==freq
        # Two independent outer sources and this inner filler.
        law=Counter()
        for a,b,v in product(src,src,freq):
            law[(a&v)|((full^a)&b)]+=src[a]*src[b]*freq[v]
        assert sum(law.values())==16**6
        programs=[(tau,mu,nu,mu,nu,tau),
                  ((I,CYC[0]),(I,TR[0]),(I,TR[2]),(I,CYC[1]),mu,tau),
                  ((P,I),(M,I),(P,I),(M,I),(P,I),(M,I))]
        tests=0
        mx=F()
        tv=F(sum(abs(law[v]-16**6//64) for v in range(64)),2*16**6)
        assert tv<1
        for w in programs:
            out=[action(w,x) for x in range(64)]
            fair=Counter(out)
            for order in permutations(range(n)):
                got=Counter()
                for v,wt in law.items():
                    z=sum(((v>>j)&1)<<i for i,j in enumerate(order))
                    got[out[z]]+=wt
                err=F(sum(abs(got[g]-fair[g]*16**6//64) for g in fair),2*16**6)
                assert err<=tv
                mx=max(mx,err)
                tests+=1
        print("PASS scaled table seed",(x,y),"rows",rows,"order tests",tests,
              "maximum tuple TV",mx)

    def parameter_checks():
        # Work in binary exponents. Never form n, the bias denominator or a full table.
        ct=0
        for ell in (2**20,2**20+201):
            for L in [(1<<(ell-1))+1,1<<ell]:
                for t in [ell,17*ell,1<<((L.bit_length()-1)//16)]:
                    assert ell<=t and t**16<=L
                    A=2*(((1<<25)*L*t+ell-1)//ell)
                    H=32*L
                    # p=2^(-d) with d=ceil(log2(2^14 L/ell)).
                    d=(((L<<14)-1)//ell).bit_length()
                    assert ell<<d>=L<<14 and ell<<d<L<<15
                    assert A>=(2048*t)<<d and H*512<=ell<<d
                    m=(1<<24)*t
                    bit_m=m.bit_length()
                    b=4096*A
                    assert -48*A+(1<<60)*t+L+5<-600*t
                    assert 5+3*L+2*(6+2*256*A+4*A)-b<-600*t
                    assert -2048*t+bit_m+ell+20<-500*t
                    assert 3*L-H+7<-60*t
                    assert bit_m+ell+10<4*t
                    assert -A//(8*(1<<d))+bit_m*2+20<-240*t
                    K0=1<<(ell//8)
                    v=(1024*t+ell-1)//ell
                    assert v<=K0//2
                    assert 100*(bit_m+4+(ell+255)//256)<=7*ell
                    assert (7*ell+100-100*(ell//8))*v<-40*100*t
                    assert v*(bit_m+2*L+4)*ell<=(1<<13)*L*t
                    assert (1<<22)*(m+K0)*(1+64*t)<=1<<(ell//5)
                    r=ell//256
                    u=K0
                    K=1<<((15*ell+31)//32)
                    D=64*K
                    assert (1<<(ell//5))*(2*u+1)**2*(1<<21)<K
                    assert u*100*(ell+r)<K
                    assert D.bit_length()<=t and 2*(K+1).bit_length()+ell<512*t
                    assert 4096*K*t+128*D*t+(2*D+1)*D.bit_length()-D*512*t<-1
                    assert 4096*K*t+128*D*t+2*D*K-8*D*(K+128*t)<-1
                    assert 8*D*(K+128*t)+1024*t+r<L
                    z=u>>(2*r+1)
                    assert z//5>1024*100*t
                    assert (u>>(2*r+3))>100*t
                    assert ((4*L+r-1)//r).bit_length()<2*t
                    ct+=1
                # General fair-completion comparison, endpoint p=1 and near 4 ell/L.
                for t in [ell,L//4]:
                    A=1<<68
                    assert -48*A*L+(1<<60)*t+L+5<-600*t
                    assert 3*L-32*L+7<-40*t
                    ct+=1
        # A cutoff of 1/2 would incorrectly stop an empty coefficient on this example.
        w=(mu,tau,mu,mu)
        probabilities=Counter(action(w,x) for x in range(1<<len(w)))
        assert F(norm2(probabilities),1<<(2*len(w)))==F(5,32)<F(1,4)
        assert 6**2>27
        print("PASS parameter instances",ct,"and an invalid threshold control")


    check_sign_and_pair()
    check_light()
    check_groups()
    check_obstruction()
    sampler_checks()
    parameter_checks()


def permutation_width():
    """Exact finite diagnostics for the constructions and obstructions. No external packages."""
    import sys
    from fractions import Fraction as F
    from itertools import permutations, product, combinations
    from collections import Counter
    from math import factorial, comb
    from random import Random

    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    rng = Random(11320261227)
    counts = Counter()


    def mul(a, b):
        return tuple(b[i] for i in a)


    def inv(a):
        return tuple(a.index(i) for i in range(len(a)))


    def identity(d):
        return tuple(range(d))


    def group(gens):
        d = len(gens[0])
        pending = [identity(d)]
        seen = set(pending)
        while pending:
            a = pending.pop()
            for b in gens:
                c = mul(a, b)
                if c not in seen:
                    seen.add(c)
                    pending.append(c)
        return tuple(sorted(seen))


    def components(d, edges):
        parts = [{i} for i in range(d)]
        for i, j in edges:
            a = next(t for t in parts if i in t)
            b = next(t for t in parts if j in t)
            if a != b:
                parts.remove(b)
                a.update(b)
        return tuple(tuple(sorted(p)) for p in parts)


    def orbit_partition(H, g, i):
        return components(len(g), [(a[i], a[g[i]]) for a in H])


    def quotient(g, parts):
        which = {i: k for k, C in enumerate(parts) for i in C}
        q = tuple(which[g[C[0]]] for C in parts)
        assert all({g[i] for i in C} == set(parts[q[k]]) for k, C in enumerate(parts))
        assert sorted(q) == list(range(len(parts)))
        return q


    def psd(mat):
        """Exact Schur complements, with explicit kernel-row checks."""
        A = [[F(x) for x in r] for r in mat]
        n = len(A)
        assert all(A[i][j] == A[j][i] for i in range(n) for j in range(i))
        for i in range(n):
            t = A[i][i]
            assert t >= 0
            if not t:
                assert not any(A[i][i:])
                continue
            for j in range(i+1, n):
                if A[j][i]:
                    w = A[j][i]/t
                    for k in range(i+1, n):
                        A[j][k] -= w*A[i][k]


    def projection_complement(parts):
        n = sum(map(len, parts))
        D = [[F(i == j) for j in range(n)] for i in range(n)]
        for C in parts:
            for i in C:
                for j in C:
                    D[i][j] -= F(1, len(C))
        return D


    def laplacian(n, edges):
        A = [[0]*n for _ in range(n)]
        for i, j in edges:
            A[i][i] += 1
            A[j][j] += 1
            A[i][j] -= 1
            A[j][i] -= 1
        return A


    def type_gap(H, g, parts):
        d = len(g)
        D = projection_complement(parts)
        # Pairs are pulled back by the actual prefixes. L/(4|H|) is the mean loss.
        choices = [mul(mul(a, g), inv(a)) for a in H]
        L = laplacian(d, [(i, c[i]) for c in choices for i in range(d)])
        # Check even when the uniform component has only weight 1/2.
        psd([[d**4*L[i][j]-len(H)*D[i][j] for j in range(d)] for i in range(d)])
        for a in H:
            q = quotient(a, parts)
            assert all(len(parts[j]) == len(parts[q[j]]) for j in range(len(q)))
        counts['type_gap'] += 1


    def check_types():
        for d in [2, 3, 4, 5]:
            S = list(permutations(range(d)))
            groups = {group([a, b]) for a in S for b in S} if d < 5 else {
                group(rng.sample(S, 2)) for _ in range(27)}
            for H in sorted(groups):
                for g in (H[1:] if d < 5 else H[1:5]):
                    for i, j in enumerate(g):
                        if i != j:
                            type_gap(H, g, orbit_partition(H, g, i))
                if len(H) <= 12:
                    R = tuple(tuple(H.index(mul(x, a)) for x in H) for a in H)
                    for g in R[1:]:
                        N = group([mul(mul(a, g), inv(a)) for a in R])
                        parts = components(len(R), [(i, a[i]) for a in N for i in range(len(R))])
                        Q = {quotient(a, parts) for a in R}
                        assert len(Q)*len(N) == len(H)
                        assert all(len({a[i] for a in Q}) == len(Q) for i in range(len(parts)))
                        type_gap(R, g, parts)
                        counts['regular_quotient'] += 1
        # A faithful class quotient on two diagonal copies of S3.
        H = tuple(s + tuple(x+3 for x in s) for s in permutations(range(3)))
        g = (1,0,2,4,3,5)
        P = orbit_partition(H, g, 0)
        assert sorted(map(len, P)) == [1, 1, 1, 3]
        assert len({quotient(a, P) for a in H}) == len(H)
        type_gap(H, g, P)
        # Proper non-normal subgroup in S3.
        a, b = (1,0,2), (0,2,1)
        assert mul(mul(b, a), inv(b)) not in group([a])
        counts['faithful_drop'] += 1


    def check_pieces():
        # For all ordered-pair orbits of each generating two-letter word in S3.
        for a, b in product(permutations(range(3)), repeat=2):
            H = group([a,b])
            orbits = {tuple(sorted({(g[i],g[j]) for g in H})) for i in range(3) for j in range(3)}
            for O in sorted(orbits):
                q = len(O)
                if q == 1:
                    continue
                rows = []
                for i,j in O:
                    row = [0]*q
                    for g in (identity(3),a,b,mul(a,b)):
                        row[O.index((g[i],g[j]))] += 1
                    rows.append(row)
                assert all(sum(col) == 4 for col in zip(*rows))
                c = 4*q**3
                psd([[16*(c-1)*(F(i==j)-F(1,q)) -
                      c*(sum(x*y for x,y in zip(rows[i],rows[j]))-F(16,q))
                      for j in range(q)] for i in range(q)])
                counts['complete_pair_piece'] += 1
        for x in product(range(-2,3), repeat=4):
            a = sum(abs(x[i]-x[j]) for i,j in combinations(range(4),2))
            for p in permutations(range(4)):
                y = [x[i] for i in p]
                z = [u+v for u,v in zip(x,y)]
                assert 2*a-sum(abs(z[i]-z[j]) for i,j in combinations(range(4),2)) >= sum(
                    abs(u-v) for u,v in zip(x,y))
                counts['spread'] += 1


    def product_at(word, bits):
        a = identity(len(word[0]))
        for g, x in zip(word,bits):
            if x:
                a = mul(a,g)
        return a


    def word_rows(word, bits, live):
        n = len(word[0])
        rows = [[0]*n for _ in range(n)]
        outputs = []
        for free in product((0,1), repeat=len(live)):
            v = list(bits)
            for i,x in zip(live,free):
                v[i] = x
            a = product_at(word,v)
            outputs.append(a)
            for i,j in enumerate(a):
                rows[i][j] += 1
        return rows, outputs


    def check_lift_tensor():
        # Wreath action on pairs, extra singleton. Distinct lifts inside each fiber.
        g = (1,0,2,3,4)
        h = (2,3,0,1,4)
        H = group([g,h])
        P = orbit_partition(H,g,0)
        assert sorted(map(len,P)) == [1,2,2]
        q = {a:quotient(a,P) for a in H}
        D = projection_complement(P)
        for _ in range(16):
            word = [rng.choice(H) for _ in range(6)]
            Q = [q[a] for a in word]
            live = sorted(rng.sample(range(6), 2))
            for bb in product((0,1),repeat=4):
                bits = [0]*6
                it = iter(bb)
                for k in range(6):
                    if k not in live:
                        bits[k] = next(it)
                rows, outputs = word_rows(word,bits,live)
                qr,_ = word_rows(Q,bits,live)
                for i,C in enumerate(P):
                    for x in C:
                        for j,T in enumerate(P):
                            assert sum(rows[x][y] for y in T) == qr[i][j]
                            for y in T:
                                assert F(sum(rows[z][y] for z in C),len(C)) == F(qr[i][j],len(T))
                # Independent live draws are paired on the same dead string.
                d = len(g)
                direct = sum(sum(rows[i][j]*D[j][k] for j in range(d))**2
                             for i in range(d) for k in range(d))
                replica = sum(D[a[i]][b[i]] for a in outputs for b in outputs for i in range(d))
                assert direct == replica
                counts['lift_and_tensor'] += 1
        # Mixing on the regular S3 action. Three batches, one live 3-cycle per batch.
        a,b,c = (1,0,2),(0,2,1),(1,2,0)
        S = group([a,b])
        N = group([c])
        T = components(6, [(i,S.index(mul(x,g))) for i,x in enumerate(S) for g in N])
        R = [tuple(S.index(mul(x,g)) for x in S) for g in [a,b,c]]*3
        assert len(T) == 2
        for z in (1,2,3):
            for bits in product((0,1),repeat=2*z):
                dead = [u for i in range(z) for u in [bits[2*i],bits[2*i+1],0]]
                rows,_ = word_rows(R[:3*z],dead,list(range(2,3*z,3)))
                qr,_ = word_rows([quotient(g,T) for g in R[:3*z]],dead,list(range(2,3*z,3)))
                diff = sum((F(rows[i][j],2**z)-F(qr[r][s],3*2**z))**2
                           for r,C in enumerate(T) for s,U in enumerate(T) for i in C for j in U)
                assert diff == F(4,4**z)
                counts['regular_mixing'] += 1


    def check_fourier():
        # At a k-th selected layer leave the actual conditional suffix unexpanded.
        S = list(permutations(range(3)))
        for trial in range(12):
            word = [rng.choice(S) for _ in range(5)]
            for mask in range(32):
                live = [i for i in range(5) if mask >> i & 1]
                bits = [rng.randrange(2) for _ in range(5)]
                row = word_rows(word,bits,live)[0][0]
                truth = [F(x,1<<len(live)) for x in row]

                def step(v, i, mode):
                    vs = [v[j] for j in inv(word[i])]
                    if mode == 'real':
                        if i not in live:
                            return vs if bits[i] else v
                        mode = 'mean'
                    if mode == 'mean':
                        return [(x+y)/2 for x,y in zip(v,vs)]
                    return [(-1)**bits[i]*(x-y)/2 for x,y in zip(v,vs)]

                for k in range(1,4):
                    def rec(v, i, left):
                        if i == 5:
                            return v
                        if left == 0:
                            return rec(step(v,i,'real'), i+1, 0)
                        mean = rec(step(v,i,'mean'), i+1, left)
                        if i in live:
                            return mean
                        branch = rec(step(v,i,'diff'), i+1, left-1)
                        return [x+y for x,y in zip(mean,branch)]
                    assert rec([F(1),F(0),F(0)],0,k) == truth
                    counts['fourier_cut'] += 1


    def field_mul(x,y,j):
        mod = (1<<j) | (1<<(j//2)) | 1
        z = 0
        while y:
            if y&1:
                z ^= x
            x <<= 1
            if x>>j:
                x ^= mod
            y >>= 1
        return z


    def bits_field(x,y,j,count):
        p = 1
        res = []
        for _ in range(count):
            res.append(bin(p&y).count('1')%2)
            p = field_mul(x,p,j)
        return res


    def search_table(mask):
        # 16 rows x 5 symbols at 1 bit, enumerating reduced field candidates.
        # A pairwise-injective label embedding is used directly in this test.
        for x,y in product(range(64),repeat=2):
            raw = bits_field(x,y,6,80)
            table = [raw[i:i+5] for i in range(0,80,5)]
            if mask:
                if all(7 <= sum(r[i] for r in table) <= 9 for i in range(5)) and all(
                        sum(r[i]*r[j] for r in table) <= 5 for i,j in combinations(range(5),2)):
                    counts['mask_candidates'] = x*64+y+1
                    return table
            else:
                if all(sum(abs(v-2) for v in [
                    sum(tuple(row[i] for i in idx)==w for row in table)
                    for w in product((0,1),repeat=3)]) <= 8
                    for idx in combinations(range(5),3)):
                    counts['assignment_candidates'] = x*64+y+1
                    return table
        raise AssertionError('scaled table search exhausted')


    def tv(a,b):
        return sum(abs(a.get(x,0)-b.get(x,0)) for x in set(a)|set(b))/2


    def check_samplers():
        for j in (2,6):
            for x in range(1,1<<j):
                assert {field_mul(x,y,j) for y in range(1<<j)} == set(range(1<<j))
                counts['field_units'] += 1
        # Distinct label polynomials on 18 labels over the four-element field.
        def hashed(v,x):
            z = 0
            for i in reversed(range(5)):
                z = field_mul(z,x,2)^((v>>i)&1)
            return z
        for i,j in combinations(range(18),2):
            assert sum(hashed(i,x)==hashed(j,x) for x in range(4)) <= max(i,j).bit_length()-1
            counts['hash_pairs'] += 1
        # Nonvacuous root-bound control on all nonempty six-bit characters.
        hist = Counter(tuple(bits_field(x,y,6,6)) for x,y in product(range(64),repeat=2))
        for test in product((0,1),repeat=6):
            if any(test):
                moment = sum(z*(-1)**sum(u*v for u,v in zip(test,x)) for x,z in hist.items())
                assert abs(moment) <= 5*64
                counts['character_checks'] += 1
        mask,assignment = search_table(True),search_table(False)
        # Rows of the mask table have zero for live. Exact propagation of 256^3 paths.
        hist = Counter({(-1,)*5:1})
        for j in range(3):
            new = Counter()
            for x,c in hist.items():
                for m in mask:
                    for a in assignment:
                        new[tuple(u if u!=-1 or not v else z for u,v,z in zip(x,m,a))] += c
            hist = new
            assert sum(hist.values()) == 256**(j+1)
        real = Counter()
        for x,c in hist.items():
            real[tuple(max(0,u) for u in x)] += F(c,256**3)
        uni = {x:F(1,32) for x in product((0,1),repeat=5)}
        g = [(1,0,2,3,4),(1,2,3,4,0),(2,0,1,3,4),(0,1,2,4,3),(2,3,4,0,1)]
        assert len(group(g))==120
        full_max = state_max = F(0)
        for idx in permutations(range(5)):
            def output(h):
                a = Counter()
                for x,p in h.items():
                    a[product_at(g,[x[i] for i in idx])] += p
                return a
            def state(h,s):
                out = Counter()
                for perm,c in h.items():
                    out[perm[s]] += c
                return out
            A,B = output(real),output(uni)
            full = tv(A,B)
            marginal = max(tv(state(A,i),state(B,i)) for i in range(5))
            assert marginal <= full <= tv(real,uni)
            full_max = max(full_max,full)
            state_max = max(state_max,marginal)
            counts['scaled_orders'] += 1
        assert 0 < state_max < full_max < 1
        print('Scaled S5 maximum TV, full product and one start:',full_max,state_max)


    def check_obstructions():
        vecs = list(product((-1,1),repeat=5))
        n = 5
        pairs = list(combinations(range(n),2))
        for trial in range(48):
            A = rng.sample(vecs,rng.randrange(1,9))
            # Overall output conditional on the first assignment.
            masks = [set(),set(),set(),{trial%n},{(trial+1)%n}]
            cond = []
            C = [[F(0) for j in range(n)] for i in range(n)]
            for a in A:
                ys = [tuple(rng.choice([-1,1]) if i in S else a[i] for i in range(n)) for S in masks]
                cond.append([F(sum(y[i] for y in ys),len(ys)) for i in range(n)])
                for i,j in product(range(n),repeat=2):
                    C[i][j] += F(sum(y[i]*y[j] for y in ys),len(A)*len(ys))
            eps = max(abs(C[i][j])/2 for i,j in pairs)
            psd([[C[i][j]-sum(h[i]*h[j] for h in cond)/len(A) for j in range(n)] for i in range(n)])
            assert len(A)*(F(1,n)+4*F(n-1,n)*eps**2) >= (1-2*F(1,5))**4
            counts['adaptive_bound'] += 1
            # Independently sample two assignment seeds and use a shared random mask.
            B = rng.sample(vecs,rng.randrange(1,9))
            Y = [tuple(b[i] if i in S else a[i] for i in range(n)) for a,b,S in product(A,B,masks)]
            eps = max(abs(F(sum(y[i]*y[j] for y in Y),2*len(Y))) for i,j in pairs)
            def innovation(U,second):
                return sum(F(sum((i in S)==second for S in masks),len(masks))**2 *
                           (1-F(sum(a[i] for a in U),len(U))**2) for i in range(n))/n
            assert innovation(A,False)**2/len(A)+innovation(B,True)**2/len(B) <= (
                F(1,n)+4*F(n-1,n)*eps**2)
            counts['joint_bound'] += 1
        # Direct enumeration of all order-3 word tests for k=4, with both
        # mask/assignment correlation and repetitions among round seeds.
        k = 4
        cube = list(product((0,1),repeat=k))
        for s in range(1,6):
            for trial in range(5):
                law = Counter()
                kept = 0
                for _ in range(1<<s):
                    x = rng.choice(cube)
                    S = [i for i,v in enumerate(rng.choice(cube)) if v]
                    kept += len(S)
                    for u in product((0,1),repeat=len(S)):
                        y = list(x)
                        for i,v in zip(S,u):
                            y[i] = v
                        law[tuple(y)] += F(1,2**(s+len(S)))
                eps = F(0)
                for coeffs in product(range(3),repeat=k):
                    signed = [F(0)]*3
                    for x in cube:
                        signed[sum(a*b for a,b in zip(x,coeffs))%3] += law[x]-F(1,16)
                    eps = max(eps,sum(map(abs,signed))/2)
                    counts['cyclic_tests'] += 1
                col = sum(p*p for p in law.values())
                assert col <= F(1,16)+4*eps**2
                assert col**(1<<s) >= F(1,2**(s*(1<<s)+kept))
                counts['collision_laws'] += 1


    def clog(z):
        return (z-1).bit_length()


    def parameters():
        # Use base-2 lengths when gigantic cardinalities are never materialized.
        for ell in (16,32,256,4096,100000,2**24,2**40):
            for b, r, w in [(1,1,2),(3,3,8),(7,7,128),(10,10,1024),
                             (3,15,5),(6,144,48),(7,300,100),(10,3072,1024),
                             (63,63,1<<63),(120,120,1<<120)] + [
                             (clog(factorial(i)),2*i,factorial(i)) for i in (5,10,37,64)]:
                for E in (1,ell,2*ell,ell**2,2**min(200,ell//4)):
                    A = E+ell+r+b+20
                    u = b+clog(2*A)
                    B = (1<<14)*(A+r*u)
                    lam = (1<<20)*w**16*B**4
                    logN = (r+1)*clog(4*lam)
                    assert 32*logN <= B
                    M,J = 64*w**6*(b+1),64*B*w**6
                    assert (J+1)*(M+1)+2 <= lam
                    assert (J+1)*(M+8*B*w**2+1) <= lam
                    assert M >= 8*w**6*(2*b+1)
                    assert J//(w*w) >= 64*B*w**4
                    feasible = (4*clog(E)<=ell-1 and 16*b+8*logN<=ell-1)
                    t = ell//8 if feasible else B
                    logK = t+logN
                    m = 2
                    while m<64*(B+t):
                        m *= 3
                    assert t<=B and 2*logK+ell-m <= -16*B
                    logh = 7+logK+4*b
                    assert 16*logh<=m
                    assert 4*18*B+m+12*logh < 4*m
                    if feasible:
                        assert logh+max(logK,clog(m))+1 <= ell
                        counts['table_parameter'] += 1
                    else:
                        counts['other_parameter'] += 1
                    if (r+1)*(b+clog(A))*65536 <= ell:
                        assert feasible
                        counts['sufficient_condition'] += 1
        assert counts['sufficient_condition'] and counts['table_parameter']
        for B in [1,2,3,8,16,32]:
            for R in [8,16,32,64]:
                m = 8*R*B
                assert comb(m,64*B)*2**(8*B) <= R**(64*B)
                counts['inclusion_bounds'] += 1



    for fn in [check_types,check_pieces,check_lift_tensor,check_fourier,
               check_samplers,check_obstructions,parameters]:
        fn()
    print('All exact finite checks passed.')
    for name in sorted(counts):
        print(name,counts[name])


def monoids_and_regularity():
    """Finite diagnostics for the paper. Python 3.8+, standard library, no network."""
    from itertools import product, combinations, permutations
    from collections import Counter, defaultdict
    from functools import lru_cache
    from random import Random
    from math import comb

    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    rng = Random(113503)
    stats = Counter()


    def mul(a, b):
        return tuple(b[x] for x in a)


    def trans(xs, w=5):
        p = tuple(range(w))
        for t in xs:
            p = mul(p, t)
        return p


    def words(n):
        return product((0, 1), repeat=n)


    def rank(rows):
        d = {}
        for x in rows:
            while x:
                i = x.bit_length()
                if i not in d:
                    d[i] = x
                    break
                x ^= d[i]
        return len(d)


    def polar_tests():
        n = 4
        for coeff in words(10):
            def q(x):
                return (sum(x[i]*coeff[i] for i in range(n)) +
                        sum(t*x[i]*x[j] for t, (i, j) in zip(coeff[n:], combinations(range(n), 2)))) % 2
            H = [0]*n
            for t, (i, j) in zip(coeff[n:], combinations(range(n), 2)):
                H[i] |= t << j
                H[j] |= t << i
            r = rank(H)
            vals = {a: q(a) for a in words(n)}
            kernel = [x for x in range(1 << n) if all(bin(x & v).count('1') % 2 == 0 for v in H)]
            h = next(z for z in range(1 << n) if all(
                vals[tuple(x >> i & 1 for i in range(n))] == bin(x & z).count('1') % 2 for x in kernel))
            cols = [v + ((h >> i & 1) << n) for i, v in enumerate(H)]
            assert rank(cols) <= r+1
            outputs = {}
            for a in vals:
                key = 0
                for x, v in zip(a, cols):
                    if x:
                        key ^= v
                assert outputs.setdefault(key, vals[a]) == vals[a]
            for mask in range(1 << n):
                S = [i for i in range(n) if mask >> i & 1]
                rr = rank([H[i] & mask for i in S])
                hidden = [i for i in range(n) if i not in S and rank([cols[j] for j in S]+[cols[i]]) ==
                          rank([cols[j] for j in S])]
                means, by_exception = Counter(), {}
                for a, v in vals.items():
                    means[tuple(a[i] if i not in S else 0 for i in range(n))] += 1-2*v
                for k, m in means.items():
                    assert m*m*(1 << rr) <= 1 << (2*len(S))
                    assert by_exception.setdefault(tuple(k[i] for i in range(n) if i not in hidden), m) == m
                    stats['quadratic restrictions'] += 1
            stats['quadratics modulo constants'] += 1
        # Noncommutative product with mixed quadratic controls.
        G = list(permutations(range(3)))
        I = G[0]
        for g, h in product(G[1:], repeat=2):
            S = {I}
            for _ in range(6):
                S |= {mul(x, y) for x in S for y in (g, h)}
            if len(S) != 6:
                continue
            for z in words(4):
                counts = {I: 1}
                for _ in range(5):
                    for j, y in enumerate((g, h)):
                        c = Counter()
                        for a, weight in counts.items():
                            for x, t in words(2):
                                bit = (x*t) ^ (x*z[2*j]) ^ (t*z[2*j+1])
                                c[mul(a, y if bit else I)] += weight
                        counts = c
                assert set(counts) == S and min(counts.values()) >= 1
                stats['noncommuting quadratic mixes'] += 1


    def small_masks():
        # Replay the two independent row / column choices used in the proof.
        # Compare each attained rank with the rank of the retained principal matrix.
        for bits in words(6):
            rows=[0]*4
            for b,(i,j) in zip(bits,combinations(range(4),2)):
                rows[i]|=b<<j
                rows[j]|=b<<i
            if rank(rows)!=4:
                continue
            for a in range(16):
                chosen=[h for i,h in enumerate(rows) if a>>i&1]
                basis=0
                for j in range(4):
                    trial=basis|(1<<j)
                    if rank([x&trial for x in chosen])>bin(basis).count("1"):
                        basis=trial
                assert bin(basis).count("1")==len(chosen)
                for b in range(16):
                    keep=a|b
                    principal=rank([h&keep for i,h in enumerate(rows) if keep>>i&1])
                    assert principal>=bin(basis&b).count('1')
                    stats['rank witnesses for two masks']+=1
        # The two opposite orders of one reset with one group.
        def test(M):
            assert {mul(a,b) for a,b in product(M,repeat=2)}==M
            ideals={a:frozenset(mul(mul(x,a),y) for x,y in product(M,repeat=2)) for a in M}
            idem=[a for a in M if mul(a,a)==a]
            for e,f in product(idem,repeat=2):
                h=mul(e,f)
                if ideals[e]==ideals[f]==ideals[h] and mul(h,h)!=h:
                    return False
            return True
        I=tuple(range(4))
        reset=[(0,1),(0,0),(1,1)]
        forward={tuple(2*(q^x)+r[q][s] for q,s in words(2)) for x in range(2) for r in product(reset,repeat=2)}
        reverse={I}|{tuple(2*j+(s^h[q]) for q,s in words(2)) for j in range(2) for h in words(2)}
        assert len(forward)==18 and test(forward)
        assert len(reverse)==9 and not test(reverse)
        stats['opposite cascade monoids']=2


    def submonoids(n):
        els = list(product(range(n), repeat=n))
        idx = {v: i for i, v in enumerate(els)}
        T = [[idx[mul(x, y)] for y in els] for x in els]
        one = idx[tuple(range(n))]
        seen = {frozenset([one])}
        todo = list(seen)
        while todo:
            s = todo.pop()
            yield tuple(sorted(s)), T, one
            for a in range(len(els)):
                if a in s:
                    continue
                ext, work = set(s), [a]
                while work:
                    x = work.pop()
                    if x in ext:
                        continue
                    ext.add(x)
                    for y in ext:
                        for b in (T[x][y], T[y][x]):
                            if b not in ext:
                                work.append(b)
                u = frozenset(ext)
                if u not in seen:
                    seen.add(u)
                    todo.append(u)


    class Table:
        def __init__(self, M, T):
            self.T, self.M = T, M
            self.size, self.C, self.act, self.elem = {}, {}, {}, {}
            ideals = {x: frozenset(T[T[u][x]][v] for u in M for v in M) for x in M}
            classes = defaultdict(list)
            for x in M:
                self.size[x] = len(ideals[x])
                classes[ideals[x]].append(x)
            self.good = True
            injective = True
            for J in classes.values():
                idem = [x for x in J if T[x][x] == x]
                if not idem:
                    assert all(T[x][y] not in J for x in J for y in J)
                    continue
                self.good &= all(T[T[x][y]][T[x][y]] == T[x][y] for x in idem for y in idem if T[x][y] in J)
                for x in J:
                    self.C[x] = (tuple(J), tuple(T[x][t] if T[x][t] in J else -1 for t in J))
                    assert max(self.C[x][1]) >= 0
                states = sorted(set(self.C[x] for x in J))
                for a in M:
                    pairs = {}
                    for x in J:
                        y = T[x][a]
                        val = self.C[y] if y in J else None
                        assert pairs.setdefault(self.C[x], val) == val
                    im = [y for y in pairs.values() if y is not None]
                    if len(set(im)) < len(im):
                        injective = False
                        continue
                    unused = iter(sorted(set(states) - set(im)))
                    self.act[tuple(J), a] = {x: (y if y is not None else next(unused)) for x,y in pairs.items()}
                    for x,y in pairs.items():
                        self.elem[x, a] = y
            assert self.good == injective

        def scan(self, x, Y):
            # Y lists the two possible letters and the chosen bit in the current direction.
            st, pos = self.C[x], 0
            while pos < len(Y):
                S, j = {st}, pos
                while j < len(Y):
                    pair, bit = Y[j]
                    nxt = {self.elem[t, a] for t in S for a in pair}
                    if None in nxt:
                        break
                    S, j = nxt, j+1
                for pair, bit in Y[pos:j]:
                    st = self.act[st[0], pair[bit]][st]
                if j == len(Y):
                    return j
                pair, bit = Y[j]
                st = self.elem[st, pair[bit]]
                stats['partial injection candidate steps'] += 1
                if st is None:
                    return j
                pos = j+1
            return pos

        def prefix(self, Y, j=0):
            T = self.T
            if j == len(self.M):
                pair, bit = Y[0]
                return 1, pair[bit]
            k, x = self.prefix(Y, j+1)
            if k == len(Y) or self.size[x] <= j:
                return k, x
            assert self.size[x] == j+1
            if x not in self.C:
                l, y = self.prefix(Y[k:], j+1)
                stats['nonregular descent calls'] += 1
                assert k+l == len(Y) or self.size[T[x][y]] <= j
                return k+l, T[x][y]
            u = self.scan(x, Y[k:])
            if u:
                l, y = self.opp.prefix(list(reversed(Y[k:k+u])), j+1)
                if l == u:
                    x = T[x][y]
                else:
                    c = self.C[x]
                    for pair, bit in Y[k:k+u-l]:
                        c = self.act[c[0], pair[bit]][c]
                    x = c[1][c[0].index(y)]
                    stats['reverse suffix table decodings'] += 1
                    assert x != -1
            k += u
            if k < len(Y):
                pair, bit = Y[k]
                x = T[x][pair[bit]]
                k += 1
                assert self.size[x] <= j
            return k, x


    def algebra():
        for M, T, one in submonoids(3):
            a = Table(M, T)
            stats['submonoids of T3'] += 1
            if not a.good:
                stats['failed idempotent tests'] += 1
                continue
            stats['passed idempotent tests'] += 1
            b = Table(M, list(zip(*T)))
            assert b.good
            a.opp, b.opp = b, a
            for _ in range(24):
                X = [(rng.choice(M),rng.choice(M)) for _ in range(rng.randint(2,14))]
                Y = list(zip(X, [rng.randrange(2) for _ in X]))
                x = one
                for pair, bit in Y:
                    x = T[x][pair[bit]]
                assert a.prefix(Y) == (len(Y), x)
                stats['monoid scans'] += 1
        assert stats['reverse suffix table decodings'] and stats['nonregular descent calls']
        # Two resets. 0 is the dead state and 1,2 are live.
        def elem(i, j):
            return (0, j, j if i == 1 else 0)
        e, f, v = elem(2, 1), elem(1, 2), elem(1, 1)
        assert mul(e, e) == e and mul(f, f) == f and mul(v, v) == v
        assert mul(mul(e, f), mul(e, f)) == (0, 0, 0)
        for l in range(1, 11):
            for x in words(l):
                p = trans([e, f]+[v if t else (0, 1, 2) for t in x]+[e], 3)
                assert (p == e) == any(x)
                stats['reset clauses'] += 1



    def split_data():
        # Exhaust all possible pullbacks for two-vertex cuts at stable support, without assuming
        # any particular labeling of the two regular edges. A complete vertex star has weight
        # at least the singleton marginal. Otherwise both pullbacks should be positive.
        for k in range(2, 6):
            edges = list(combinations(range(k), 2))
            masks = list(range(1 << k))
            for i in range(1, 1 << len(edges)):
                E = [p for j,p in enumerate(edges) if (i >> j) & 1]
                deg = Counter(x for e in E for x in e)
                if len(deg) != k:
                    continue
                cuts = [set((s,t) for s,t in E if ((m >> s) ^ (m >> t)) & 1) for m in masks]
                if set(E) not in cuts:
                    continue
                stats['bipartite graphs'] += 1
                assert all(set(E)-c in cuts for c in cuts)
                # A singleton target with a loop-free image has no source
                # edge wholly in either pullback. Its crossing mass, averaged
                # over labels, equals the corresponding two incoming marginals.
                for x, y in product(masks, repeat=2):
                    if bin(x).count('1')+bin(y).count('1')!=2:
                        continue
                    if any(((m>>u)&(m>>v)&1) for m in (x,y) for u,v in E):
                        continue
                    for u,v in E:
                        num=sum(((m>>u)&1)+((m>>v)&1) for m in (x,y))
                        assert num==int((u,v) in cuts[x])+int((u,v) in cuts[y])
                    stats['singleton pullbacks without loops']+=1
                for x, y in product(masks, repeat=2):
                    if bin(x).count('1') + bin(y).count('1') != 4:
                        continue
                    if bool(cuts[x]) != bool(cuts[y]):
                        assert any({e for e in E if v in e} <= (cuts[x]|cuts[y]) for v in range(k))
                    stats['admissible cut pullbacks'] += 1
        # Check multiplicities for all abstract residual transitions on at most five
        # reachable states, including the split and merge of three-color triples.
        for r in (2, 3, 4):
            ed1 = (tuple(range(r)),)
            ed2 = ((0, 1), (2, 3)) if r == 2 else ((0, 1, 2), (0, 3, 4))
            for k in range(r,6):
                for E,F in product([ed1,ed2] if r <= 3 else [ed1], repeat=2):
                    s, t = len(set().union(*E)),len(set().union(*F))
                    if max(s,t) > k:
                        continue
                    maps = [x for x in product(range(t), repeat=s) if all(
                        tuple(sorted(x[i] for i in A)) in F for A in E)]
                    for w in product(range(1,k-s+2),repeat=s):
                        if sum(w)!=k:continue
                        for a,b in product(maps,repeat=2):
                            cnt = [0]*t
                            for i in range(s):
                                cnt[a[i]]+=w[i]
                                cnt[b[i]]+=w[i]
                            if any(not x or x%2 for x in cnt): continue
                            if r==2 and s==t==4:
                                assert (a[0]//2 == a[2]//2)==(b[0]//2 == b[2]//2)
                            if r==3 and s==t==5:
                                assert a[0]==b[0]==0
                                assert (len(set(a))==5)==(len(set(b))==5)
                            if r==3 and s==5 and t==3:
                                assert a[0]==b[0]
                            if r==3 and s==3 and t==5:
                                assert a.index(0)==b.index(0)
                            stats['residual multiplicity transitions'] += 1
        # All 5-state layer pairs modulo renaming the outputs. A two-regular
        # bipartite multigraph splits into two perfect matchings.
        choices=set()
        for p in permutations(range(5)):
            for X in words(5):
                a=tuple(p[i] if X[i] else i for i in range(5))
                b=tuple(i if X[i] else p[i] for i in range(5))
                choices.add((a,b))
        for a,b in choices:
            assert sorted(a+b)==[0,0,1,1,2,2,3,3,4,4]
            assert len(set(a))==len(set(b))>=3
            for v in range(1,32):
                V=[i for i in range(5) if v>>i&1]
                im=set(a[i] for i in V)|set(b[i] for i in V)
                assert len(im)>=len(V)
                if len(im)==len(V):
                    assert all((a[i] in im)==(b[i] in im)==(i in V) for i in range(5))
                stats['support transitions']+=1
        stats['normalized regular layers']=len(choices)
        # Generate program tests on a platform-independent list.
        return sorted(choices)


    @lru_cache(None)
    def all_maps(P):
        out = {tuple(range(5)):1}
        for pair in P:
            new = Counter()
            for a, v in out.items():
                for b in pair:
                    new[mul(a, b)] += v
            out = new
        return out


    def check_gap(P):
        # For every pair/triple and every coloring, including non-surjective ones.
        N = 1 << len(P)
        for r in (2,3):
            colors = [c for c in product(range(r),repeat=5) if c[0]==0 and
                      all(c[i]<=max(c[:i])+1 for i in range(1,5))]
            for A in combinations(range(5),r):
                im = Counter()
                for t,h in all_maps(P).items():
                    im[tuple(sorted(t[i] for i in A))]+=h
                for c in colors:
                    fail = sum(h for J,h in im.items() if len({c[i] for i in J})<r)
                    assert fail==0 or fail*4096>=N
                    stats['coloring gaps modulo color names']+=1


    def quad(vals):
        # The truth table index is binary, with earlier input the high bit.
        d = list(vals)
        h = 1
        while h<len(d):
            for j in range(len(d)):
                if j&h:d[j]^=d[j^h]
            h*=2
        assert all(not t or bin(i).count('1')<=2 for i,t in enumerate(d))
        stats['quadratic truth tables']+=1


    @lru_cache(None)
    def check_transmission(P,A,end):
        """Read the actual residual functions on all suffixes, check the edge
        splitting, then reconstruct each action from the one-edge cuts."""
        r=len(A)
        ends=sorted(set(end))
        c=tuple(ends.index(i) for i in end)
        f,g=[None]*(len(P)+1),[None]*(len(P)+1)
        f[-1]=tuple((x,) for x in c)
        for i in reversed(range(len(P))):
            a,b=P[i]
            f[i]=tuple(f[i+1][a[x]]+f[i+1][b[x]] for x in range(5))
        T={A}
        sizes=[]
        for i in range(len(P)+1):
            E={tuple(sorted(f[i][s] for s in S)) for S in T}
            for edge in E:
                assert all(len(set(z))==r for z in zip(*edge))
            assert len(E)<= (2 if r<=3 else 1)
            g[i]=E
            sizes.append(len(set().union(*T)))
            if i<len(P):
                T={tuple(sorted(t[s] for s in S)) for t in P[i] for S in T}
        assert len(g[0])==len(g[-1])==1
        cuts=[i for i in range(len(g)) if len(g[i])==1]
        if r==2:
            for i in range(len(P)):
                if sizes[i]<sizes[i+1]:
                    stats['conditioned growth positions']+=1
            cuts=[0,len(P)]
        recon={():tuple(range(r))}
        for l,u in zip(cuts,cuts[1:]):
            L,R=next(iter(g[l])),next(iter(g[u]))
            answers={}
            fixed=[i for i in range(l,u) if sizes[i]<sizes[i+1]]
            fibers=defaultdict(list)
            for bits in words(u-l):
                args=list(L)
                for bit in bits:
                    args=[z[bit*(len(z)//2):(bit+1)*(len(z)//2)] for z in args]
                ans=tuple(R.index(z) for z in args)
                assert len(set(ans))==r
                answers[bits]=ans
                fibers[tuple(bits[i-l] for i in fixed)].append(ans)
            if r in (2,3):
                for group in fibers.values():
                    assert len(set(group))<=2
                    quad([int(z!=group[0]) for z in group])
            else:
                assert u-l==1
            if r==3 and u-l>=2:
                stats['three-color excursions']+=1
            recon={x+y:mul(a,b) for x,a in recon.items() for y,b in answers.items()}
        left=next(iter(g[0]))
        for bits,ans in recon.items():
            truth=trans([p[x] for p,x in zip(P,bits)])
            assert tuple(ans[left.index(f[0][s])] for s in A)==tuple(c[truth[s]] for s in A)
            stats['transmitted permutations']+=1
        stats['transmission systems']+=1


    def rankmap(t):
        return len(set(t))


    def run(P, X, l, u):
        return trans([P[i][X[i]] for i in range(l,u)])


    def trials(P):
        a=0
        B=[]
        for j in range(1,len(P)+1):
            if min(map(rankmap,all_maps(P[a:j])))<=3:
                B.append((a,j))
                a=j
        return B


    def mark(P,B,r):
        danger=set()
        for i,(a,b) in enumerate(B):
            H=all_maps(P[a:b])
            assert min(map(rankmap,H))<=r
            if min(map(rankmap,H))<r:danger.add((i,i))
            for j in range(i+1,len(B)):
                c,d=B[j]
                J=all_maps(P[c:d])
                mid=all_maps(P[b:c])
                for x in H:
                    if rankmap(x)!=r:continue
                    for y in J:
                        if rankmap(y)!=r:continue
                        vals=[rankmap(mul(mul(x,z),y)) for z in mid]
                        if min(vals)<r:
                            danger.add((i,j))
                        else:
                            check_transmission(P[b:c],tuple(sorted(set(x))),y)
        minimal=sorted([(i,j) for i,j in danger if not any(i<=s<=t<=j and (s,t)!=(i,j)
                         for s,t in danger)], key=lambda p:p[1])
        ans=[]
        for i,j in minimal:
            stats['minimal markers level '+str(r)]+=1
            if j>i:
                for X in words(B[j][1]-B[i][0]):
                    h=B[i][0]
                    Y=(0,)*h+X
                    if (rankmap(run(P,Y,*B[i]))==rankmap(run(P,Y,*B[j]))==r and
                        rankmap(run(P,Y,h,B[j][1]))<r):
                        assert all(rankmap(run(P,Y,*B[k]))>r for k in range(i+1,j))
                        stats['marker witnesses']+=1
            if not ans or B[i][0]>=ans[-1][1]:
                ans.append((B[i][0],B[j][1]))
        return ans


    def test_program(P):
        B3=trials(P)
        B2=mark(P,B3,3)
        B1=mark(P,B2,2)
        N=len(P)
        for X in words(N):
            used=set()
            def literal(a,b):
                assert used.isdisjoint(range(a,b))
                used.update(range(a,b))
                return run(P,X,a,b)
            def piece(a,b,r):
                if r==4:
                    assert min(map(rankmap,all_maps(P[a:b])))>=4
                    slots=[i for i in range(a,b) if rankmap(P[i][0])<5]
                    if len(slots)>=2:
                        l,u=slots[0],slots[-1]
                        check_transmission(P[l+1:u],tuple(sorted(set(P[l][X[l]]))),P[u][X[u]])
                    return literal(a,b)
                B=[e for e in (B2 if r==2 else B3) if a<=e[0] and e[1]<=b]
                left,right=tuple(range(5)),tuple(range(5))
                while B:
                    l,u=B.pop(0)
                    left=mul(left,piece(a,l,r+1))
                    x=literal(l,u)
                    a=u
                    left=mul(left,x)
                    if rankmap(x)<=r:
                        assert rankmap(x)==r
                        break
                while B:
                    l,u=B.pop()
                    right=mul(piece(u,b,r+1),right)
                    y=literal(l,u)
                    b=l
                    if rankmap(y)<=r:
                        assert rankmap(y)==r
                        A=tuple(sorted(set(x)))
                        check_transmission(P[a:b],A,y)
                        z=mul(literal(a,b),y)
                        assert len({z[t] for t in A})==r
                        return mul(mul(left,z),right)
                    right=mul(y,right)
                return mul(mul(left,piece(a,b,r+1)),right)
            ans=tuple(range(5))
            a=0
            for l,u in B1:
                ans=mul(ans,piece(a,l,2))
                # Expand the selected level-two word into its own trial atoms and gaps.
                q=l
                for s,t in B2:
                    if l<=s and t<=u:
                        ans=mul(ans,piece(q,s,3))
                        ans=mul(ans,literal(s,t))
                        q=t
                assert q==u
                a=u
            ans=mul(ans,piece(a,N,2))
            assert len(used)==N and ans==run(P,X,0,N)
            stats['decoded inputs']+=1
        stats['decoded programs']+=1



    def regular_tests():
        layers=split_data()
        def layer():
            a,b=rng.choice(layers)
            c=list(range(5))
            rng.shuffle(c)
            return mul(a,c),mul(b,c)
        for j in range(66):
            P=tuple(layer() for _ in range(4+j%7))
            if j<22:
                check_gap(P)
            test_program(P)
        ident=tuple(range(5))
        entry=(ident,(0,3,4,1,2))
        orient=(ident,(0,1,2,4,3))
        exit=((0,1,2,1,2),(0,3,4,3,4))
        # An excursion with accumulated inner products, followed by a reset.
        seq=(entry,orient,exit)
        check_transmission(seq,(0,1,2),(0,1,2,1,2))
        seq2=(entry,orient,entry,orient,entry,orient,exit)
        check_transmission(seq2,(0,1,2),(0,1,2,1,2))
        check_transmission(seq2,(1,2),(1,0,1,0,1))
        for P in [seq*3, (exit,)+seq2+(exit,), (entry,orient)*4, (orient,)*5]:
            test_program(P)
            check_gap(P)
        assert stats['three-color excursions'] and stats['minimal markers level 2']
        # Exact two-track recurrence at width six.
        A=tuple(tuple(3*(i//3)+p[i%3] for i in range(6)) for p in ((0,1,0),(2,2,1)))
        assert sorted(A[0]+A[1])==[x for x in range(6) for _ in range(2)]
        c=lambda i:(i//3)^int(i%3==2)
        D={(0,5):1}
        for m in range(1,129):
            nxt=Counter()
            for (i,j),count in D.items():
                for t in A:
                    nxt[t[i],t[j]]+=count
            D=nxt
            assert sum(D.values())==2**m and sum(h for (i,j),h in D.items() if c(i)==c(j))==1
            stats['width-six lengths']+=1
        assert rankmap(mul(A[0],A[1]))==2

        swap=(2,1,0,3,4,5)
        left=[A,tuple(mul(t,swap) for t in A)]
        order=tuple(j for a in range(2) for j in range(6) if c(j)==a)
        inv=tuple(order.index(j) for j in range(6))
        right=[tuple(mul(mul(inv,t),order) for t in A)]*2
        for layer in left+right:
            assert sorted(layer[0]+layer[1])==sorted(A[0]+A[1])
        def count_maps(block):
            hist={tuple(range(6)):1}
            for layer in block:
                nxt=Counter()
                for t,k in hist.items():
                    for h in layer:
                        nxt[mul(t,h)]+=k
                hist=nxt
            return hist
        for m in range(2,42,2):
            blocks=[left]+[[A,A]]*(m//2)+[right]
            for i in range(len(blocks)):
                for j in range(i+1,len(blocks)+1):
                    H=count_maps(sum(blocks[i:j],[]))
                    if j==i+1:
                        assert min(map(rankmap,H))==2
                    mass=sum(k for t,k in H.items() if rankmap(t)==1)
                    if (i,j)==(0,len(blocks)):
                        assert 1<=mass<=16
                    else:
                        assert mass==0
                    stats['width-six trial intervals']+=1



    polar_tests()
    small_masks()
    algebra()
    regular_tests()
    for name, count in sorted(stats.items()):
        print('%8d  %s' % (count,name))
    print('PASS - finite exact checks only')


def adaptive_and_hitting():
    """Local finite checks for the paper. Python 3.8+, standard library, no files or network."""
    from collections import Counter, defaultdict
    from functools import lru_cache
    from fractions import Fraction as F
    from itertools import product, permutations, combinations
    from math import comb
    from random import Random

    if not __debug__:
        raise SystemExit("Run without -O. The checks use assert.")

    def bits(n):
        return product((0, 1), repeat=n)

    def mul(a, b):
        return tuple(b[j] for j in a)

    def step(q, d, labels, x):
        return (q + d*x[labels[q]]) % len(labels)

    def test_three():
        # All mixed C3 steps. A label can recur only on the unique unreachable
        # node at the next active layer and must be a singleton on both sides.
        parts = ((0, 1, 0), (0, 0, 2), (0, 1, 1), (0, 1, 2))
        first = ((0, 0, 0), 1, (), frozenset(((7, (0, 0, 0)),)))
        states = Counter({first: 1})
        counts = []
        for _ in range(4):
            new = Counter()
            all_extensions = 0
            for (a, h, forbidden, reachable), count in states.items():
                for b in parts:
                    links = [(i, (i-h) % 3) for i in range(3) if a.count(a[i]) == 1
                             and i not in forbidden and b.count(b[(i-h) % 3]) == 1]
                    for choose in bits(len(links)):
                        pairs = [e for e, take in zip(links, choose) if take]
                        for d in (1, 2):
                            all_extensions += count
                            images = set()
                            for mask, u in reachable:
                                for v in bits(3):
                                    if any(v[j] != u[i] for i, j in pairs):
                                        continue
                                    if any(v[j] != v[b[j]] for j in range(3)):
                                        continue
                                    target = 0
                                    for q in range(3):
                                        if mask >> q & 1:
                                            target |= 1 << ((q+d*v[q]) % 3)
                                    images.add((target, v))
                            assert images
                            if all(mask not in (1, 2, 4) for mask, _ in images):
                                new[b, d, tuple(j for i, j in pairs), frozenset(images)] += count
            states = new
            counts.append((all_extensions, sum(states.values())))
        assert counts[-1][1] == 0 and counts[-2][1] > 0
        # Composite negative control on the full set of settings.
        for x in bits(2):
            for q in range(4):
                assert step((q+2) % 4, 1, (0, 1, 0, 1), x) == (step(q, 1, (0, 1, 0, 1), x)+2) % 4
        print("PASS C3 (extensions of surviving prefixes, nonsynchronizing)", counts)

    def legal_word(rng, p, length):
        # Generate a valid overlapping policy by propagating the union of all
        # previously used coordinates reaching each state.
        past = [set() for _ in range(p)]
        labels_used = 0
        word = []
        for i in range(length):
            d = rng.randrange(1, p)
            labels = []
            for q in range(p):
                pool = [j for j in range(max(0, labels_used-2*p), labels_used) if j not in past[q]]
                if pool and rng.randrange(4):
                    labels.append(rng.choice(pool))
                else:
                    labels.append(labels_used)
                    labels_used += 1
            if len(set(labels)) == 1:
                labels[0] = labels_used
                labels_used += 1
            nxt = [set() for _ in range(p)]
            for q, j in enumerate(labels):
                for target in (q, (q+d) % p):
                    nxt[target].update(past[q] | {j})
            word.append((d, tuple(labels)))
            past = nxt
        return word, labels_used

    def run_word(word, x):
        image = tuple(range(len(word[0][1])))
        for d, lab in word:
            image = tuple(step(q, d, lab, x) for q in image)
        return image

    def rank_one(maps, p):
        images = {frozenset(range(p))}
        todo = list(images)
        while todo:
            now = todo.pop()
            for t in maps:
                z = frozenset(t[i] for i in now)
                if len(z) == 1:
                    return True
                if z not in images:
                    images.add(z)
                    todo.append(z)
        return False

    def test_toggles():
        rng = Random(113)
        trials = toggles = overlap = chronological = boundary = 0
        for p in (2, 3, 5, 7):
            for trial in range(18):
                length = 8*p
                word, n = legal_word(rng, p, length)
                locations = defaultdict(list)
                for i, (d, row) in enumerate(word):
                    for q, j in enumerate(row):
                        locations[j].append((i, q, d))
                moves = []
                for j, loc in sorted(locations.items()):
                    assert max(i for i, q, d in loc)-min(i for i, q, d in loc) <= p-2
                    assert len(set(q for i, q, d in loc)) == len(loc)
                    for i, q, d in loc:
                        assert not any(k > i and z == (q+d) % p for k, z, _ in loc)
                    overlap += int(len(set(i for i, q, d in loc)) > 1)
                    pred = list(range(p))
                    for i, q, d in loc:
                        pred[q] = (q+d) % p
                    x = [int(j == a) for a in range(n)]
                    assert run_word(word, x) == tuple(pred)
                    assert len(set(pred)) < p
                    moves.append(tuple(pred))
                    toggles += 1
                assert rank_one(moves, p)
                for start, end in ((0, length), (p, length-p)):
                    internal = [j for j in range(n) if all(start <= i < end for i,q,d in locations[j])]
                    for q in range(p):
                        err = Counter()
                        for j in internal:
                            err[moves[j][q]] += 1
                            err[q] -= 1
                        for d, _ in word[start:end]:
                            err[(q+d) % p] -= 1
                            err[q] += 1
                        norm = sum(map(abs, err.values()))
                        assert norm <= 4*p
                        if start == 0:
                            assert norm == 0
                        boundary += int(norm > 0)
                # Ordered windows on scaled lengths. Check a literal bit assignment,
                # guarding every label that crosses a window edge.
                W = 2*p
                paths = {tuple(range(p)): ()}
                for a in range(0, length, W):
                    allowed = [j for j, loc in locations.items() if all(a <= i < a+W for i,q,d in loc)]
                    nxt = dict(paths)
                    for image, seq in paths.items():
                        for j in allowed:
                            z = mul(image, moves[j])
                            nxt.setdefault(z, seq+(j,))
                    paths = nxt
                    one = next((z for z in paths if len(set(z)) == 1), None)
                    if one:
                        assert run_word(word, [int(i in paths[one]) for i in range(n)]) == one
                        chronological += 1
                        break
                trials += 1
        assert boundary > 0 and overlap > 0 and chronological > 0
        print("PASS windows, toggles, reused labels, boundary rows, scaled ordered resets",
              trials, toggles, overlap, boundary, chronological)

    def test_signatures():
        rng = Random(753)
        checks = 0
        for p in (2,3,5):
            for trial in range(8):
                word, n = legal_word(rng, p, 3)
                # The pure terms inserted before and after use fresh coordinates.
                word = [(1,(n,)*p), (p-1,(n+1,)*p)] + word + [(1,(n+2,)*p)]
                hist = {}
                for x in bits(n+3):
                    vec = ((x[n]-x[n+1]) % p,)+tuple(x[j] for d,row in word[2:-1] for j in row)+(x[n+2],)
                    actual = run_word(word, x)
                    out = []
                    for q in range(p):
                        y = (q+vec[0]) % p
                        for i,(d,row) in enumerate(word[2:-1]):
                            y = (y+d*vec[1+p*i+y]) % p
                        out.append((y+vec[-1]) % p)
                    assert tuple(out) == actual == hist.setdefault(vec,actual)
                    checks += 1
        print("PASS joint suffix vector on literal inputs",checks)

    ID = (0,1,2)
    PERMS = list(permutations(ID))
    SING = [t for t in product(ID, repeat=3) if len(set(t)) < 3]

    def program(rng,n):
        ans = []
        for _ in range(n):
            t = rng.randrange(10)
            if t < 4:
                ans.append((ID, rng.choice(PERMS)))
            elif t < 8:
                ans.append((rng.choice(SING), ID))
            else:
                ans.append((rng.choice(SING), rng.choice(SING)))
        return ans

    def run(prog,x,start=0):
        for menu,b in zip(prog,x):
            start=menu[b][start]
        return start

    def clause_ok(clauses,x):
        for tag,lits in clauses:
            if tag == 'or':
                if not any(x[j] == b for j,b in lits):
                    return False
            elif sum(x[j] for j in lits) % 2 != tag:
                return False
        return True

    def density(clauses):
        used=set()
        p=F(1)
        for tag,lits in clauses:
            idx = [j for j,b in lits] if tag == 'or' else lits
            assert len(set(idx)) == len(idx) and not set(idx) & used and idx
            used.update(idx)
            p *= 1-F(1,2**len(idx)) if tag == 'or' else F(1,2)
        return p

    def literals(fixing):
        return [('or',[(i,b)]) for i,b in fixing.items()]

    def prefix(prog,H,block):
        # Menus already normalized. Optional resets have bit 0.
        slots = [i for i,m in enumerate(prog) if m[0] not in PERMS]
        comp = {i for i in slots if prog[i][1] not in PERMS}
        anchor = -1
        fixing = {}
        for j in slots:
            for b,t in enumerate(prog[j]):
                if len(set(t)) == 1:
                    anchor,fixing = j,{j:b}
            for i in slots:
                if i >= j:
                    break
                inside = [k for k in slots if i<k<j]
                if len(inside)>H or set(inside)&comp:
                    continue
                for b,t in enumerate(prog[i]):
                    if len(set(t))!=2:
                        continue
                    images = {t}
                    for k in range(i+1,j):
                        if k not in slots:
                            images={mul(m,q) for m in images for q in prog[k]}
                    for c,r in enumerate(prog[j]):
                        if len(set(r))==2 and any(len(set(mul(m,r)))==1 for m in images):
                            anchor,fixing=j,{i:b,j:c,**{k:1 for k in inside}}
        rem = [k for k in slots if k>anchor]
        guards=[]
        if rem:
            fixing[rem[0]]=fixing[rem[-1]]=0
            for i in range(1,len(rem)-block,block):
                group = rem[i:i+block]
                if not comp.intersection(group):
                    guards.append(('or',[(j,0) for j in group]))
        return literals(fixing)+guards, len(guards)

    def prefix_check(prog,H,block):
        n=len(prog)
        clauses,num = prefix(prog,H,block)
        vals = list(bits(n))
        goals = [run(prog,x) for x in vals]
        valid = [i for i,x in enumerate(vals) if clause_ok(clauses,x)]
        assert len(valid) == density(clauses)*(1<<n) and valid
        # Hypercube distance transform, independent of the prefix selection proof.
        feasible = []
        for v in ID:
            dist = [0 if value==v else n+10 for value in goals]
            for j in range(n):
                bit = 1 << j
                for i in range(1<<n):
                    if not i & bit:
                        a,b = dist[i], dist[i|bit]
                        dist[i],dist[i|bit]=min(a,b+1),min(b,a+1)
            if max(dist[i] for i in valid)<=7:
                feasible.append(v)
        assert feasible
        return feasible[0],clauses,len(valid),num

    def two_state_clauses(menus, start, end, ids, vsets):
        # Relabel by local active state names (including padding). Scan the
        # resulting width-two transformation list backwards to a first reset.
        n=len(menus)
        def eval2(x):
            q=start
            for i,b in enumerate(x):
                q=menus[i][b][q]
            return int(q==end)
        total = sum(eval2(x) for x in bits(n))
        assert total
        s=F(total,1<<n)
        active=[]
        trailing=[]
        leaves=[]
        for i in reversed(range(n)):
            a,b=menus[i]
            constants=[j for j,t in enumerate((a,b)) if t[0]==t[1]]
            if len(constants)==1:
                c=constants[0]
                leaves.append((active+[(i,c)],list(trailing)))
                active=active+[(i,1-c)]
            elif len(constants)==2:
                leaves.append((active,list(trailing)+[i]))
                break
            else:
                trailing.append(i)
        else:
            leaves.append((active,list(trailing)))
        initial=[]
        result=None
        for path,free in leaves:
            x=[0]*n
            for i,b in path:
                x[i]=b
            offset=eval2(x)
            coeff=[]
            for i in free:
                x[i]=1
                if eval2(x)!=offset:
                    coeff.append(i)
                x[i]=0
            if s>=F(7,8):
                if not coeff and offset:
                    if len(initial)<len(leaves)-1:
                        initial.append(path[-1])
                    else:
                        result=[]
                        break
                else:
                    assert initial
                    result=[('or',initial)]
                    break
            elif coeff or offset:
                result=literals(dict(path))
                if coeff:
                    result.append((1-offset,coeff))
                break
        assert result is not None and density(result)>=s**12
        assert all(not clause_ok(result,x) or eval2(x) for x in bits(n))
        vsets[0]+=1
        return [(tag,[(ids[j],b) for j,b in lit] if tag=='or' else [ids[j] for j in lit])
                for tag,lit in result]

    def suffix(prog, start, accept, e, stats):
        # First layer of this suffix is the first low-minimum layer.
        # Every accepting path must visit a designated top, at latest at the
        # unique accepting terminal. Identify terminal colors before counting.
        original_prog, original_accept = prog, accept
        if prog and len(accept) > 1:
            prog = list(prog)
            prog[-1] = tuple(tuple(int(q in accept) for q in f) for f in prog[-1])
            accept = {1}
        n=len(prog)
        xs=list(bits(n))
        paths=[]
        for x in xs:
            q=start
            z=[q]
            for b,menu in zip(x,prog):
                q=menu[b][q]
                z.append(q)
            paths.append(z)
        probs=continuations(prog,accept)
        top = [max(ID,key=w.__getitem__) for w in probs]
        bottom = [min(ID,key=w.__getitem__) for w in probs]
        assert accept == {top[-1]}
        first = Counter(next((i for i in range(1,n+1) if z[i]==top[i]),n+1) for z in paths)
        j=max(range(1,n+1),key=first.__getitem__)
        allowed=[{start}]+[set(ID)-{top[i] if i<j else bottom[i]} for i in range(1,n)]+[set(accept)]
        live=[idx for idx,z in enumerate(paths) if all(q in allowed[i] for i,q in enumerate(z))]
        P=F(len(live),1<<n)
        assert P>=e*e/(4*n)
        counts=Counter((i,q) for idx in live for i,q in enumerate(paths[idx]))
        bad=[(i,q) for i,m in enumerate(prog) for q in allowed[i] if any(t[q] not in allowed[i+1] for t in m)]
        rare={(i,q) for i,q in bad if 4*counts[i,q]<len(live)}
        high=sorted({i for i,q in bad if (i,q) not in rare})
        kept=[idx for idx in live if all(paths[idx][i]!=q for i,q in rare)]
        assert F(len(kept),1<<n)>=P**4
        common=Counter(tuple(xs[t][i] for i in high) for t in kept).most_common(1)[0][0]
        fixed=dict(zip(high,common))
        # Compare deaths to the original graph throughout.
        use=[set(s) for s in allowed]
        for i,q in bad:
            if (i,q) in rare or prog[i][fixed[i]][q] not in allowed[i+1]:
                use[i].discard(q)
        assert all(use)
        # The unique accepting terminal is the last cut.
        cuts=sorted({i for i in range(n) if len(use[i])==1}|{n})
        clauses=literals(fixed)
        for l,r in zip(cuts,cuts[1:]):
            current=[next(iter(use[l]))]*2
            maps=[]
            labels=[]
            for i in range(l,r):
                dest=sorted(allowed[i+1])
                if len(dest)==1:
                    dest*=2
                if i in fixed:
                    current=[prog[i][fixed[i]][q] for q in current]
                else:
                    menu=tuple(tuple(dest.index(t[q]) for q in current) for t in prog[i])
                    maps.append(menu)
                    labels.append(i)
                    current=dest
            good=[int(q in use[r]) for q in current]
            assert any(good)
            if sum(good)==1:
                clauses+=two_state_clauses(maps,0,good.index(1),labels,stats)
        assert density(clauses)>=P**96
        assert all(not clause_ok(clauses,x) or run(original_prog,x,start) in original_accept
                   for x in xs)
        stats[1]+=len(rare)
        stats[2]+=len(high)
        return clauses

    def continuations(prog,accept):
        rows=[tuple(F(int(i in accept)) for i in ID)]
        for a,b in reversed(prog):
            v=rows[-1]
            rows.append(tuple((v[a[i]]+v[b[i]])/2 for i in ID))
        return rows[::-1]

    def test_hitting():
        rng=Random(1137)
        stats=[0,0,0]
        checked=guards=witnesses=instances=0
        for n in range(3,11):
            for trial in range(45):
                prog=program(rng,n)
                accept=set(rng.sample(ID,1+trial%2))
                rows=continuations(prog,accept)
                e=rows[0][0]
                if not e:
                    continue
                i=next(t for t in range(1,n+1) if min(rows[t])<=e/2)
                v,cp,ct,g=prefix_check(prog[:i-1],12,4)
                assert rows[i-1][v]>=e/2
                cs=suffix(prog[i-1:],v,accept,e,stats)
                assert density(cp)*density(cs)>0
                instances+=1
                witnesses+=ct*density(cs)*(1<<(n-i+1))
                checked+=ct
                guards+=g
        left=(0,1,1)
        mid=(0,2,2)
        right=(0,0,1)
        for k,block in [(7,2),(10,3),(13,4)]:
            prog=[(left,left)]+[(mid,ID)]*k+[(right,right)]
            _,_,ct,g=prefix_check(prog,block*3,block)
            guards+=g
            checked+=ct
            assert g==3
            for x in bits(k):
                if all(0 in x[j:j+block] for j in range(0,3*block,block)):
                    for j in range(k):
                        y=x[:j]+(1-x[j],)+x[j+1:]
                        assert '1'*(3*block+1) not in ''.join(map(str,y))
        assert all(stats) and guards and witnesses.denominator==1
        print("PASS prefix/suffix instances, prefix inputs, guards, joint witnesses, two-state tests, rare, fixed",
              instances,checked,guards,int(witnesses),*stats)

    def test_terminal_identification():
        # Normalized 12-bit comparison with 1365 (binary 010101010101).
        # The identity, when present, is the second choice.
        pref = [((2,1,2), ID), ((1,1,2), ID)] * 5
        pref += [((2,1,2), ID), ((1,1,0), (0,1,0))]
        drop = ((0,2,2), ID)
        suf = [((1,0,1),)*2] + [drop]*10 + [((0,1,1), ID), drop]
        accept = {0,1}
        original = list(suf)
        rows = continuations(pref + suf, accept)
        e = rows[0][0]
        v = prefix_check(pref, 12, 4)[0]
        assert len(pref) + len(suf) == 25 and e == F(8390315, 16777216)
        assert v == 0 and rows[len(pref)][v] == F(1025, 4096)
        for tol in (e, F(1,2)):
            i = next(t for t in range(1, len(rows)) if min(rows[t]) <= tol/2)
            assert i == len(pref) + 1 == 13 and rows[i-1][v] >= tol/2
            clauses = suffix(suf, v, accept, tol, [0,0,0])
            assert suf == original and accept == {0,1}
            assert density(clauses) == F(1,4)
            hits = [x for x in bits(len(suf)) if clause_ok(clauses, x)]
            assert len(hits) == 2048 and all(run(original, x, v) in accept for x in hits)
            print("PASS 25-bit terminal identification, threshold", tol,
                  "formula density 1/4 (2048 of 8192)")

    def test_adaptive_permutations():
        rng=Random(3113)
        moves=[s for s in PERMS if s!=ID]
        def pair(s):
            return tuple(i for i in ID if s[i]!=i)
        def units(seq):
            idx=[]
            for i,s in enumerate(seq):
                if not i or seq[i-1]!=s or len(pair(s))==3:
                    idx.append([])
                idx[-1].append(i)
            return idx
        support_checks=0
        for seq in product(moves,repeat=4):
            if len(units(seq))!=4:
                continue
            for i in ID:
                support={i}
                for s in seq:
                    support |= {s[q] for q in support}
                assert len(support)==3
                support_checks+=1
        for s,t in product(moves,repeat=2):
            if len(units((s,t)))<2:
                continue
            for v in product(range(4),repeat=3):
                energy=sum((v[i]-v[r[i]])**2 for r in (s,t) for i in ID)
                assert energy*2>=(max(v)-min(v))**2
        assert 288*36<2**16
        # A label first used in the interior, then reused at the third state.
        seq0=[(1,0,2)]*3+[(0,2,1)]
        labels0=[(0,1,None),(2,3,None),(4,5,None),(None,6,2)]
        policy_checks=shared=private=merges=0
        def policies():
            yield seq0,labels0
            for _ in range(240):
                seq=[]
                labels=[]
                past=[set() for _ in ID]
                used=0
                for i in range(14):
                    s=rng.choice(moves)
                    if i and len(pair(seq[-1]))==2 and rng.randrange(3)==0:
                        s=seq[-1]
                    row=[None]*3
                    nxt=[set(z) for z in past]
                    for q in pair(s):
                        allowed=[j for j in range(used) if j not in past[q]]
                        if allowed and rng.randrange(3):
                            row[q]=rng.choice(allowed)
                        else:
                            row[q]=used
                            used+=1
                        nxt[q].add(row[q])
                        nxt[s[q]].update(past[q]|{row[q]})
                    past=nxt
                    labels.append(row)
                    seq.append(s)
                yield seq,labels
        for seq,labels in policies():
            U=units(seq)
            num={i:j for j,group in enumerate(U) for i in group}
            occ=defaultdict(list)
            mixed=[]
            past=[set() for _ in ID]
            for i,(s,row) in enumerate(zip(seq,labels)):
                nxt=[set(z) for z in past]
                for q in pair(s):
                    j=row[q]
                    assert j not in past[q]
                    occ[j].append((i,q))
                    nxt[q].add(j)
                    nxt[s[q]].update(past[q]|{j})
                past=nxt
                mixed.append(len({row[q] for q in pair(s)})>1)
            for cut in range(len(seq)):
                crossing=[j for j,loc in occ.items() if loc[0][0]<cut<=loc[-1][0]]
                assert len(crossing)<=3
                shared+=len(crossing)
            for j,loc in occ.items():
                assert len(loc)<=3 and num[loc[-1][0]]-num[loc[0][0]]<=2
                assert sum(not mixed[i] for i in set(k for k,q in loc))<=1
                t=ID
                for s,row in zip(seq,labels):
                    t=tuple(s[q] if row[q]==j else q for q in t)
                if any(mixed[i] for i,q in loc):
                    assert len(set(t))<3
            for group in U:
                if len(pair(seq[group[0]]))!=2:
                    continue
                independent=[i for i in group if mixed[i] and all(len(occ[labels[i][q]])==1 for q in pair(seq[i]))]
                assert sum(mixed[i] for i in group)-len(independent)<=6
                private+=len(independent)
            policy_checks+=1
        # Every doubly stochastic multiset of three maps obtained by choosing one
        # row permutation for each input state. Check the merge argument directly.
        for cols in product(PERMS,repeat=3):
            maps=list(zip(*cols))
            for c,d in product(ID,repeat=2):
                if all(t[c]==d for t in maps):
                    continue
                A=[i for i in ID if i!=c]
                B=[i for i in ID if i!=d]
                ok=False
                for a,b,t in product(A,B,maps):
                    z={t[c],t[a]}
                    if len({d if u==d else b for u in z})==1:
                        ok=True
                        break
                assert ok
                merges+=1
        # Exhaust the rank-one/retained tail dichotomy for transposition runs.
        trunc=0
        for n in range(2,6):
            for kinds in bits(n):
                idx=[i for i,u in enumerate(kinds) if u]
                if len(idx)<2:
                    continue
                count=0
                for x in bits(n+len(idx)):
                    t=u=ID
                    it=iter(x)
                    for i,m in enumerate(kinds):
                        a=next(it)
                        b=next(it) if m else a
                        trans=(a,1-b,2)
                        t=mul(t,trans)
                        if i>=idx[-2]:
                            u=mul(u,trans)
                    if len(set(u))==3:
                        count+=1
                    else:
                        assert t==u
                    trunc+=1
                assert count*4==2**(n+len(idx))
        print("PASS permutation supports, policies, shared labels across cuts, private mixed steps, heavy triples, truncations",
              support_checks,policy_checks,shared,private,merges,trunc)

    def test_potential():
        def phi(k):
            return F(2,2**k)-F(1,3**k)
        assert F(7,8)**8 < F(1,2) and F(5,4)**32 < 2**11
        assert F(7,8)**11 < F(1,4)
        subcubes=0
        for k in range(1,97):
            cost=surv=finish=F(0)
            for s in range(k+1):
                prob=F(comb(k,s)*3**(k-s),4**k)
                c=F(1,2**s)*phi(k-s) if s<k else F(0)
                assert c==F(2,2**k)-F(1,2**s*3**(k-s))-F(int(s==k),2**k)
                cost+=prob*c
                surv+=prob*F(int(s<k),2**s)
                finish+=prob*int(s==k)
                subcubes+=1
            assert surv==F(7,8)**k-F(1,8)**k
            assert phi(k)-cost==F(3,8)**k-F(1,3)**k+F(1,8)**k
            assert finish==F(1,4)**k
            assert phi(k)-cost-finish/32>=finish/16
        for h in (18,19,24,130,131,192,256,512):
            r=1<<(h-1)
            a=F(1,2**(20*h))
            assert (34*r*r)**2*r*a<1
            assert 10*r*(2**(11*h)*a+F(7,8)**(32*h)+F(1,4)**(32*h))+3*r*r*(F(1,4)**(32*h)+a)<F(1,4)
            assert F(h-2,32)-F(1,16)-F(1,4)>F(h,128)
            assert F(2**((h-2)//2),64)-F(1,4)>F(h,128)
        # All actual masks and fair conditional assignments for a small formula.
        formula=[('or',[(0,0),(1,1)]),('or',[(2,1)]),(0,[3,4])]
        assert density(formula)==F(3,16)
        legal=0
        for mask in bits(5):
            rows=list(bits(5))
            force=[]
            for kind,c in formula:
                support=[j for j,b in c] if kind=='or' else c
                if all(mask[i] for i in support):
                    force.append(('or',c[:1]) if kind=='or' else (kind,c))
            rows=[x for x in rows if clause_ok(force,x)]
            assert len(rows)==2**(5-len(force))
            for kind,c in formula[:2]:
                selected=[(j,b) for j,b in c if mask[j]]
                survive=sum(all(x[j]!=b for j,b in selected) for x in rows)
                assert F(survive,len(rows)) == F(int(len(selected)<len(c)),2**len(selected))
            for x in rows:
                if any(all(y[i]==x[i] for i in range(5) if mask[i]) and clause_ok(formula,y) for y in bits(5)):
                    legal+=1
                else:
                    raise AssertionError('a partial clause has no completion')
        print("PASS potential conditional cases, extendible mask/assignment pairs",subcubes,legal)

    def test_linear():
        # Exact tiny F3 polynomial sampler, including nonuniform binary-grid
        # rounding. F9 uses u^2 = -1. Check its pushforward on modular signs.
        def times(x,y):
            a,b=x%3,x//3
            c,d=y%3,y//3
            return (a*c-b*d)%3+3*((a*d+b*c)%3)
        def row(u,v):
            out=[]
            z=1
            for i in range(4):
                out.append(((z%3)*(v%3)+(z//3)*(v//3))%3)
                z=times(z,u)
            return tuple(out)
        counts=Counter(row(j%9,(j//9)%9) for j in range(256))
        raw=Counter()
        for x,m in counts.items():
            for y,n in counts.items():
                raw[tuple(int((a+b)%3!=0) for a,b in zip(x,y))]+=m*n
        assert sum(raw.values())==2**16
        # Tiny binary source modulo X^3+X+1.
        def binary(x,y):
            z=1
            out=[]
            for _ in range(4):
                out.append(bin(y&z).count('1')%2)
                a=z
                z=0
                for i in range(3):
                    if (x>>i)&1:
                        z^=a
                    a=(a<<1)^(11 if a&4 else 0)
            return tuple(out)
        small=Counter(binary(i,j) for i in range(8) for j in range(8))
        joint=Counter()
        for x,m in raw.items():
            for y,n in small.items():
                joint[tuple(a^b for a,b in zip(x,y))]+=m*n
        mx=0
        for coeff in product(range(3),repeat=4):
            err=[0]*3
            for x in bits(4):
                err[sum(a*b for a,b in zip(x,coeff))%3]+=joint[x]-2**18
            # Squared length of E[omega^f] difference times 2^44.
            sq=sum(t*t for t in err)-sum(a*b for a,b in combinations(err,2))
            mx=max(mx,sq)
        assert 0<mx*16<2**44
        print("PASS scaled binary/ternary field sampler, worst squared phase error", F(mx,2**44))

    def test_separation():
        # For a balanced block, maximize the signed row norm over all width-3
        # oblivious programs by enumerating unlabeled partitions at each cut.
        def partitions(prefix, length, largest):
            if len(prefix)==length:
                yield prefix
            else:
                for j in range(min(largest+2,3)):
                    yield from partitions(prefix+(j,),length,max(largest,j))
        def collapse(x):
            d={}
            return tuple(d.setdefault(j,len(d)) for j in x)
        reachable={(0,)}
        for i in range(4):
            later=set()
            for q in reachable:
                for f in partitions((),2*(max(q)+1),-1):
                    later.add(collapse(f[2*z+b] for z in q for b in (0,1)))
            reachable=later
        maxima=[]
        for order in ((0,1,2,3),(0,2,1,3),(0,2,3,1)):
            signs=[(-1)**(x[order[0]]*x[order[1]]+x[order[2]]*x[order[3]]) for x in bits(4)]
            best=0
            for states in reachable:
                count=[0]*3
                for q,v in zip(states,signs):
                    count[q]+=v
                best=max(best,sum(map(abs,count)))
            assert best<=14
            maxima.append(best)
        assert maxima[0]==14
        # Signed one-pair matrix: (A+B+C-D)(A+B+C-D)^T <= 8 I.
        for a,b,c,d in product(PERMS,repeat=4):
            m=[[int(a[i]==j)+int(b[i]==j)+int(c[i]==j)-int(d[i]==j) for j in ID] for i in ID]
            # The four paths must factor through two successive permutation menus.
            if mul(tuple(a.index(j) for j in ID),b)!=mul(tuple(c.index(j) for j in ID),d):
                continue
            z=[[8*int(i==j)-sum(x*y for x,y in zip(m[i],m[j])) for j in ID] for i in ID]
            assert all(z[i][i]>=0 for i in ID)
            assert all(z[i][i]*z[j][j]>=z[i][j]**2 for i,j in combinations(ID,2))
            assert sum(z[0][i]*z[1][(i+1)%3]*z[2][(i+2)%3]-z[0][i]*z[1][(i+2)%3]*z[2][(i+1)%3] for i in ID)>=0
        def dihedral(g,h):
            r,s=g
            a,b=h
            return ((r+(-1)**s*a)%4,s^b)
        trials=0
        for n in range(1,7):
            yes=on_support=0
            for w in bits(2*n+1):
                z=w[0]
                a=b=truth=z
                group=(2*z,0)
                for x,y in zip(w[1::2],w[2::2]):
                    # 2 denotes the waiting state.
                    queries=['x' if a==0 else 'u']
                    a=x if a==0 else 2
                    queries.append('y' if a!=2 else 'x')
                    a=a*y if a!=2 else (2 if x else 1)
                    queries.append('y' if a==2 else 'v')
                    a=1-y if a==2 else a
                    assert len(set(queries))==3
                    b=x if b==0 else 2
                    b=b*y if b!=2 else (2 if y else 1)
                    b=1-x if b==2 else b
                    truth^=x*y
                    for t in ((x,0),(0,y),(-x,0),(0,y)):
                        group=dihedral(group,t)
                assert a==b==truth and group==(2*truth,0)
                yes+=int(a==0)
                on_support+=int(a==0 and truth==0)
                trials+=1
            assert yes==on_support==2**(2*n)
        print("PASS four-bit state partitions, max signed numerators /16, gadget inputs",
              len(reachable),maxima,trials)

    def test_group_words():
        def inv(s):
            return tuple(s.index(i) for i in ID)
        def comm(a,b):
            return mul(mul(a,b),mul(inv(a),inv(b)))
        def power(a,r):
            z=ID
            for i in range(r):
                z=mul(z,a)
            return z
        # S3 gives a genuine odd-order commutator.
        a,b=(1,0,2),(0,2,1)
        c=comm(a,b)
        assert c!=ID and power(c,3)==ID
        assert {comm(u,v) for u,v in product(PERMS,repeat=2)}=={ID,c,power(c,2)}
        for x,y in bits(2):
            assert comm(power(a,x),power(b,y))==power(c,x*y)
        counts=Counter({0:1})
        for m in range(1,25):
            nxt=Counter()
            for i,v in counts.items():
                nxt[i]+=3*v
                nxt[(i+1)%3]+=v
            counts=nxt
            assert sum(counts.values())==4**m
            # Norm in the Eisenstein integers, with |3 + omega|^2=7.
            u,v=counts[0]-counts[2],counts[1]-counts[2]
            assert u*u-u*v+v*v==7**m
        assert abs(F(counts[0],4**24)-F(1,3))<F(1,1000)
        # For all orders and menus sampled below compare literal laws and
        # Fourier inversion in Z[omega] at a short length.
        rng=Random(774)
        trials=0
        for m in (2,3,4):
            for _ in range(20):
                order=list(range(2*m))
                rng.shuffle(order)
                menu=[(rng.choice(PERMS),rng.choice(PERMS)) for j in order]
                hist=Counter()
                conditioned=Counter()
                # Compute the event by multiplying the literal read-twice
                # factors, independently of the exponent calculation.
                for x in bits(2*m):
                    s=ID
                    for j,(l,r) in zip(order,menu):
                        s=mul(s,(l,r)[x[j]])
                    value=ID
                    for i in range(0,2*m,2):
                        g,h=(ID,a)[x[i]],(ID,b)[x[i+1]]
                        for factor in (g,h,inv(g),inv(h)):
                            value=mul(value,factor)
                    if value==ID:
                        conditioned[s]+=1
                    exp=sum(x[i]*x[i+1] for i in range(0,2*m,2))%3
                    assert value==power(c,exp)
                    hist[s,exp]+=1
                # Average the read-once program separately by layer under U.
                uniform=Counter({ID:1})
                for choices in menu:
                    nxt=Counter()
                    for g,num in uniform.items():
                        for f in choices:
                            nxt[mul(g,f)]+=num
                    uniform=nxt
                for s in PERMS:
                    p0,p1,p2=[hist[s,i] for i in ID]
                    assert uniform[s]==p0+p1+p2
                    assert uniform[s]+(2*p0-p1-p2)==3*conditioned[s]
                W=sum(conditioned.values())
                assert W==sum(comb(m,k)*3**(m-k) for k in range(0,m+1,3))
                trials+=1
        # Abelian pointwise collapse with repeated and interleaved labels.
        for mod in range(2,10):
            for _ in range(10):
                terms=[tuple(rng.randrange(j) for j in (5,mod,mod)) for _ in range(24)]
                folded=[[sum((u,v)[t] for i,u,v in terms if i==j)%mod for t in range(2)] for j in range(5)]
                for x in bits(5):
                    assert sum((u,v)[x[i]] for i,u,v in terms)%mod==sum(row[t] for t,row in zip(x,folded))%mod
        print("PASS S3 commutator exponent counts, sampled menus, abelian inputs",24,trials,2560)

    def test_full_consumption():
        # A node has a remaining coordinate set and a residual truth table.
        # Equal nodes can share any valid continuation. Enumerate every
        # choice of the next coordinate separately at each node.
        @lru_cache(None)
        def choices(node):
            scope,table=node
            options=[]
            for i in range(len(scope)):
                rest=scope[:i]+scope[i+1:]
                options.append(frozenset((rest,tuple(v for j,v in enumerate(table)
                                                    if ((j>>i)&1)==b)) for b in (0,1)))
            return options

        @lru_cache(None)
        def possible(layer):
            if not next(iter(layer))[0]:
                return True
            for actions in product(*(choices(node) for node in layer)):
                children=frozenset.union(*actions)
                if len(children)<=3 and possible(children):
                    return True
            return False

        def admits(k,table):
            scope=tuple(range(k))
            return possible(frozenset(((scope,table),(scope,tuple(1-x for x in table)))))

        totals=[]
        for k in range(1,5):
            # Tables identified with their complements, so f(0)=0.
            size=1<<k
            accepted=0
            for j in range(1<<(size-1)):
                table=tuple((j<<1)>>i&1 for i in range(size))
                linear=all(table[i]==(sum(table[1<<t] for t in range(k) if i>>t&1)&1)
                           for i in range(size))
                feasible=admits(k,table)
                assert linear==feasible
                accepted+=int(feasible)
            totals.append(accepted)
            possible.cache_clear()
            choices.cache_clear()
        for k in range(2,8):
            assert not admits(k,tuple(int(j&3==3) for j in range(1<<k)))
        print("PASS full-consumption complementary tables up to complementation, counts by arity",totals)

    def test_whitebox():
        rng=Random(11304)
        ct=0
        for w in (2,3,4,5,8):
            for n in range(1,11):
                for trial in range(4):
                    # Alternative nodes may query different fresh variables.
                    # Give two choices per layer, and average all adaptive paths.
                    net=[[(rng.randrange(2),rng.randrange(w),rng.randrange(w)) for _ in range(w)] for _ in range(n)]
                    b=(2*w*n-1).bit_length()+trial
                    actual=Counter()
                    for u in bits(n):
                        q=0
                        for row,t in zip(net,u):
                            q=row[q][1+t]
                        actual[q]+=1
                    if n<=5:
                        explicit=Counter()
                        for x in bits(2*n):
                            q=0
                            for i,row in enumerate(net):
                                q=row[q][1+x[2*i+row[q][0]]]
                            explicit[q]+=1
                        assert all(explicit[q]==actual[q]*2**n for q in range(w))
                    cur=[2**b]+[0]*(w-1)
                    for row in net:
                        out=[0]*w
                        for q,(_,i,j) in enumerate(row):
                            out[i]+=cur[q]
                            out[j]+=cur[q]
                        cur=[z//2 for z in out]
                    assert all(F(cur[q],2**b)<=F(actual[q],2**n) for q in range(w))
                    assert 2**b-sum(cur)<=w*n
                    ct+=1
        print("PASS rounded white-box propagation",ct)


    test_three()
    test_toggles()
    test_signatures()
    test_adaptive_permutations()
    test_hitting()
    test_terminal_identification()
    test_potential()
    test_linear()
    test_separation()
    test_group_words()
    test_full_consumption()
    test_whitebox()
    print("PASS finite checks only. Asymptotic error and space bounds are analytic.")


def fourier_growth():
    """Finite checks for the paper. Python >= 3.8, standard library, no I/O except stdout."""
    from collections import Counter, defaultdict
    from fractions import Fraction as Q
    from itertools import product, permutations
    from math import comb
    from random import Random

    if not __debug__:
        raise RuntimeError("Run without -O to enable the checks.")

    rng = Random(11305)
    ID = tuple(range(4))
    P4 = list(permutations(ID))
    ALL = list(product(ID, repeat=4))
    LOW = [f for f in ALL if len(set(f)) <= 2]
    R3 = [f for f in ALL if len(set(f)) == 3]
    assert len(LOW) == 88 and len(R3) == 144
    def mul(f, g):
        return tuple(g[i] for i in f)

    def evaluate(program, mask, start=ID):
        f = start
        for i, layer in enumerate(program):
            f = mul(f, layer[(mask >> i) & 1])
        return f

    def pop(x):
        return bin(x).count("1")

    def fwht(a):
        """Integer, unnormalized transform of values indexed in little-endian bit order."""
        a = list(a)
        step = 1
        while step < len(a):
            for block in range(0, len(a), 2*step):
                for i in range(block, block+step):
                    u, v = a[i], a[i+step]
                    a[i], a[i+step] = u+v, u-v
            step *= 2
        return a

    def spectrum(values):
        n = len(values).bit_length()-1
        assert len(values) == (1 << n)
        f = fwht(values)
        assert sum(t*t for t in f) == (1 << n)*sum(t*t for t in values)
        levels = [0]*(n+1)
        for s, t in enumerate(f):
            levels[pop(s)] += abs(t)
        return [Q(t, 1 << n) for t in levels]

    def by_matrix(program, payoff):
        """Transform from products of unscaled sums and differences, no truth table."""
        rows = [[1, 0, 0, 0]]
        for lo, hi in program:
            out = []
            for sign in (1, -1):
                for row in rows:
                    z = [0]*4
                    for j, v in enumerate(row):
                        z[lo[j]] += v
                        z[hi[j]] += sign*v
                    out.append(z)
            rows = out
        return [sum(x*y for x, y in zip(row, payoff)) for row in rows]

    def exact(program, payoff):
        vals = [payoff[evaluate(program, x)[0]] for x in range(1 << len(program))]
        assert by_matrix(program, payoff) == fwht(vals)
        return spectrum(vals)

    def show(name, levels):
        print(name, " ".join(str(x) for x in levels))

    def check_true_maxima():
        """Every Boolean function on n <= 4 has width <= 4 via its residual truth tables."""
        for n in range(1, 5):
            size = 1 << n
            degrees = [pop(i) for i in range(size)]
            maxima = [-1]*(n+1)
            winners = [None]*(n+1)
            for table in range(1 << size):
                coeffs = fwht((table >> i) & 1 for i in range(size))
                sums = [0]*(n+1)
                for k,v in zip(degrees, coeffs):
                    sums[k] += abs(v)
                for k in range(n+1):
                    if sums[k] > maxima[k]:
                        maxima[k], winners[k] = sums[k], table
            for k, table in enumerate(winners):
                vals = tuple((table >> j)&1 for j in range(size))
                states, program = [vals], []
                for _ in range(n):
                    children, layer = [], []
                    for bit in range(2):
                        transition = []
                        for v in states:
                            child = v[bit::2]
                            if child not in children:
                                children.append(child)
                            transition.append(children.index(child))
                        layer.append(tuple(transition + [0]*(4-len(states))))
                    assert len(children) <= 4
                    states = children
                    program.append(tuple(layer))
                payoff = [v[0] for v in states]+[0]*(4-len(states))
                assert by_matrix(program, payoff) == fwht(vals)
                assert exact(program, payoff)[k] == Q(maxima[k], size)
            show("Exact width-four maxima n=%d, k=0 through n" % n,
                 [Q(v, size) for v in maxima])

    def polynomial_product(a, b, degree):
        out = [0]*min(degree+1, len(a)+len(b)-1)
        for i, x in enumerate(a):
            if x:
                for j in range(min(len(b), len(out)-i)):
                    out[i+j] += x*b[j]
        return out

    def polynomial_power(a, m, degree):
        out = [1]
        while m:
            if m & 1:
                out = polynomial_product(out, a, degree)
            m >>= 1
            if m:
                a = polynomial_product(a, a, degree)
        return out

    def depth3_levels(b, h, groups, degree):
        """All masses up to degree, using the unique split on disjoint variables."""
        clause = [2**b-1] + [comb(b, j) for j in range(1, b+1)]
        group = polynomial_power(clause, h, degree)
        group[0] = 2**(b*h) - group[0]  # complement the group
        word = polynomial_power(group, groups, degree)
        total = 2**(b*h*groups)
        word[0] = total-word[0]         # complement the product
        return [Q(v, total) for v in word]

    def depth3_program(b, h, groups):
        # 0 waiting, 1 clause satisfied, 2 current group failed, 3 previous success
        layers = []
        for _ in range(groups):
            for j in range(h):
                for i in range(b):
                    def step(state, bit):
                        if state == 3:
                            return 3
                        good = state == 1 or (state == 0 and bit == 1)
                        if i+1 < b:
                            return 2 if state == 2 else int(good)
                        if j+1 < h:
                            return 0 if good else 2
                        return 3 if good else 0
                    layers.append(tuple(tuple(step(s, x) for s in ID) for x in (0, 1)))
        return layers

    def xy_program(j):
        # state = 2*q + s
        first = tuple(tuple(2*x + s % 2 for s in ID) for x in (0, 1))
        last = tuple(tuple((s % 2) ^ ((s//2)*y) for s in ID) for y in (0, 1))
        return [first, last]*j

    def check_spectra():
        for j in range(1, 9):
            a = xy_program(j)
            sign = exact(a, [1, -1, 1, -1])
            bit = exact(a, [0, 1, 0, 1])
            assert sign == [Q(comb(2*j, k), 2**j) for k in range(2*j+1)]
            assert sum(sign) == 2**j
            assert bit == [(1-sign[0])/2] + [v/2 for v in sign[1:]]
            assert sum(v*Q(2, 5)**k for k, v in enumerate(sign)) == Q(49, 50)**j
            if j == 4:
                show("xy sign, four pairs", sign)
        trials = 0
        for b, h, groups in product(range(1, 5), range(1, 5), range(1, 6)):
            n = b*h*groups
            if n > 16:
                continue
            layers = depth3_program(b, h, groups)
            vals = exact(layers, [0, 0, 0, 1])
            assert vals == depth3_levels(b, h, groups, n)
            if (b, h, groups) == (2, 3, 2):
                show("OR-AND-OR, b=2 h=3 M=2", vals)
            trials += 1
        selected = 0
        for b in range(1, 5):
            h = b*2**b
            q = Q(1, 2**b)
            p = (1-q)**h
            for k in range(1, 7):
                groups = k // p
                n = groups*b*h
                assert n <= k*b*b*8**b
                degree = n if n <= 150 else k
                levels = depth3_levels(b, h, groups, degree)
                chosen = comb(groups,k)*(b*b*p/(1-q))**k*(1-p)**(groups-k)
                assert levels[k] >= chosen >= Q(b*b, 8)**k
                if k == 1 and b == 2:
                    assert degree == 144
                    show("144-bit lower family, levels 0 through 3", levels[:4])
                selected += 1
        print("Exact spectra passed for", trials, "depth-three truth tables,",
              selected, "lower-family parameter choices and eight quadratic signs.")

    def image(f):
        return tuple(sorted(set(f)))

    def decode(x, u):
        a = image(x)
        return a[0] if u == 1 else a[-1]

    def encode(x, j):
        return 1 if x[j] == min(x) else -1

    def edge(x, y):
        plus = encode(y, decode(x, 1))
        minus = encode(y, decode(x, -1))
        return (plus-minus)//2, (plus+minus)//2

    def sign_law(seq):
        """Equation (16) for the full transformation, with H and J vector-valued."""
        x, y = seq[0], seq[-1]
        a = [edge(left, right) for left, right in zip(seq, seq[1:])]
        out = Counter()
        def add(fn, even, odd):
            # twice the weight for each sign, to keep this integer
            for u in (1, -1):
                out[fn(u)] += even + u*odd
        prod_eta = prod_alpha = 1
        for alpha, beta in reversed(a):
            add(lambda u: (decode(y, u),)*4, abs(beta)*prod_eta, beta*prod_alpha)
            prod_eta *= abs(alpha)
            prod_alpha *= alpha
        add(lambda u: tuple(decode(y, u*encode(x, j)) for j in ID), prod_eta, prod_alpha)
        return {key: value for key, value in out.items() if value}

    def check_pairs():
        r, s, t = (0,1,2,2), (0,1,1,3), (0,0,2,3)
        assert len(image(mul(r,s))) == len(image(mul(s,t))) == 2
        assert mul(mul(r,s), t) == (0,)*4
        assert evaluate([(r,r), (s,s)]*40, 0)[:2] == (0,1)
        edges = {}
        for x, y in product(LOW, repeat=2):
            alpha, beta = edge(x, y)
            assert abs(alpha)+abs(beta) == 1
            assert tuple(decode(y, alpha*encode(x, j)+beta) for j in ID) == mul(x,y)
            assert sign_law([x, y]) == {mul(x,y): 2}
            edges[x, y] = (alpha, beta)
        # All triples, including duplicated singleton images.
        for x, y, z in product(LOW, repeat=3):
            a, b = edges[x,y]
            c, d = edges[y,z]
            a0 = min(x)
            z0, z1 = min(z), max(z)
            assert all(z[y[k]] == (z0 if c*(a*(1 if k == a0 else -1)+b)+d == 1 else z1)
                       for k in x)
        chains = 0
        for length in (1, 3, 4, 9, 27, 90):
            for _ in range(160):
                seq = [rng.choice(LOW) for _ in range(length)]
                f = ID
                for x in seq:
                    f = mul(f, x)
                assert sign_law(seq) == {f: 2}
                chains += 1
        # A persistent pair with changing *image*, flipping by a nonlinear edge sign.
        # State 2*q+s after each block, new q is the current input.
        switch = tuple(tuple(2*x+((s%2)^((s//2)*x)) for s in ID) for x in (0,1))
        assert image(switch[0]) != image(switch[1])
        for n in range(2, 13):
            prog = [switch]*n
            vals = exact(prog, [1, -1, 1, -1])
            phase = [(-1)**pop(x & (x >> 1)) for x in range(2**n)]
            assert vals == spectrum(phase)
            for x in range(2**n):
                seq = [switch[(x >> i)&1] for i in range(n)]
                f = evaluate(prog, x)
                assert f[0] != f[1] and sign_law(seq) == {f:2}
            if n == 9:
                show("moving pair, nine adjacent bits", vals)
        print("Pair identities passed on", len(edges), "edges,", len(LOW)**3,
              "triples,", chains, "additional chains and every moving-pair word through length 12.")


    def check_signed_contraction():
        """Binary symbols. Exhaust input words and exact resampling weights for each chain."""
        tables = list(product((-1, 0, 1), repeat=4))
        n = 8
        words = list(product(range(2), repeat=n))
        tests = [[t]*n for t in tables] + [[rng.choice(tables) for _ in range(n)]
                                            for _ in range(100)]
        nr = ns = short = 0
        for gs in tests:
            def sigma(j, left, right):
                return gs[j][2*left+right] or 1
            r = sum(Q(g.count(0), 4) for g in gs[1:])
            w = Q(0)
            for j in range(1, n-1):
                w += Q(sum(sigma(j, l, u)*sigma(j+1, u, k)
                           != sigma(j, l, v)*sigma(j+1, v, k)
                           for l, u, v, k in product(range(2), repeat=4)), 16)
            changes = 0
            for ref in words:
                # Sum over the two possible new symbols and the switched left neighbor.
                for j in range(n):
                    for left, new in product(range(2), repeat=2):
                        old = ref[j]
                        a = sigma(j, left, new)*sigma(j, left, old) if j else 1
                        b = (sigma(j+1, new, ref[j+1])*sigma(j+1, old, ref[j+1])
                             if j+1 < n else 1)
                        changes += a*b < 0
            assert Q(changes, 4*len(words)) <= w+2
            if w+r < 1:
                short += 1
                continue
            if r >= Q(1, 32):
                nr += 1
            else:
                ns += 1
            for x in (0,1):
                row = [0,0]
                for word in words:
                    left, value = x, 1
                    for y, g in zip(word, gs):
                        value *= g[2*left+y]
                        left = y
                    row[left] += value
                assert Q(sum(map(abs, row)), len(words)) <= Q(127,128)
        assert nr and ns and short
        print("Signed means passed for", nr, "reset cases,", ns,
              "orientation cases and", short, "small-weight cases (reference estimate only).")

    def perm_action(source, target, f):
        return tuple(target.index(f[j]) for j in source)

    def inverse(p):
        return tuple(p.index(i) for i in range(len(p)))

    def check_light_segment(b):
        # Original width-three rare merger with a fourth wire. Noncommuting
        # permutations are composed onto the rank-three options between the ends.
        left, right = (0,1,2,2), (0,0,2,3)
        merg = (0,3,2,3)
        perms = [p for p in P4 if p[1] == 1]
        perm_layer = (0,1,3,2)  # only used outside the two compulsory ends
        mid_perm = (2,1,0,3)
        layers = [(ID, perm_layer), (left, left)]
        for i in range(b):
            if i == 3:
                layers.append((ID, mid_perm))
            layers.append((mul(merg, perms[(3*i+i//2+1)%6]), ID))
        layers.extend([(right,right), (ID, mid_perm)])
        n = len(layers)
        slots = [i for i, pair in enumerate(layers) if any(len(set(g)) < 4 for g in pair)]
        left_slot, right_slot = slots[0], slots[-1]
        # Detect dangerous intervals using all possible products with strict skips.
        dangerous = set()
        for a, c in product(slots, repeat=2):
            if c <= a:
                continue
            maps = {layers[a][0]}
            for j in range(a+1, c):
                options = [f for f in layers[j] if len(set(f)) == 4]
                maps = {mul(v, f) for v in maps for f in options}
            if any(len(image(mul(v, layers[c][0]))) <= 2 for v in maps):
                dangerous.add((a,c))
        assert dangerous == {(left_slot, right_slot)} and Q(1, 2**b) < Q(1,64)
        inside = layers[left_slot+1:right_slot]
        def triple(bits):
            f = mul(evaluate(inside, bits), right)
            return perm_action(image(left), image(right), f)
        # The only bad gap requires all b optional slots to skip.
        skip = sum(1 << (j-left_slot-1) for j in slots[1:-1])
        base = triple(0)
        gens = [mul(triple(1 << i), inverse(base)) for i in range(len(inside))]
        assert any(mul(p,q) != mul(q,p) for p,q in product(gens,repeat=2))
        records = defaultdict(list)
        clean_counts = Counter()
        for bits in range(2**n):
            mid = (bits >> (left_slot+1)) & (2**len(inside)-1)
            bad = mid & skip == skip
            f = evaluate(layers, bits)
            assert (len(image(f)) == 2) == bad
            prefix = layers[0][bits & 1]
            suffix = layers[-1][bits >> (n-1)]
            labels = ((bits >> left_slot)&1, (bits >> right_slot)&1)
            if bad:
                word = evaluate(inside, mid)
                expected = mul(mul(mul(mul(prefix, left), word), right), suffix)
            else:
                word = base
                for i in reversed(range(len(gens))):
                    if (mid >> i) & 1:
                        word = mul(gens[i], word)
                assert word == triple(mid)
                clean_counts[word] += 1
                expected = tuple(suffix[image(right)[word[image(left).index(left[prefix[j]])]]]
                                 for j in ID)
            assert f == expected
            records[bad, prefix, suffix, labels, word].append(bits)
        assert min(clean_counts.values())*64 >= 2**n
        assert sum(map(len, records.values())) == 2**n
        for (bad, _, _, _, _), indices in records.items():
            # Actual normalized norm of the record at 1/(64 L_n), checked
            # by integer arithmetic with the common denominator suppressed.
            a = [0]*(1 << n)
            for i in indices:
                a[i] = 1
            den = 64*((2*n-1).bit_length())
            weights = [den**(n-i) for i in range(n+1)]
            val = sum(abs(v)*weights[pop(i)] for i,v in enumerate(fwht(a)))
            assert val <= 2*len(indices)*den**n
            if bad:
                assert len(indices) == 1
        return len(records), 2**n

    def check_block_replacement():
        """Exact multilinear expansion in point masses, with a rank-three exception."""
        programs = [
            [(ID, (0,1,2,2)), ((0,1,2,2), (0,0,2,3))],
            [((0,1,2,2), ID), ((0,1,1,3), (0,0,2,3))],
            [((0,0,2,3), (0,1,2,2)), (ID, (1,0,3,2)), ((0,1,1,3), ID)],
            [((0,1,2,2), (0,1,1,3)), ((0,0,2,3), (0,1,1,3))],
        ]
        count = Counter()
        for words in product(*(range(2**len(p)) for p in programs)):
            orig = [evaluate(p, w) for p, w in zip(programs, words)]
            good = [f if len(set(f)) <= 2 else (0,)*4 for f in orig]
            count[sum(f != g for f,g in zip(orig,good))] += 1
            expected = ID
            for f in orig:
                expected = mul(expected, f)
            result = Counter()
            for subset in range(1 << len(programs)):
                terms = Counter({ID:1})
                for i,(f,g) in enumerate(zip(orig,good)):
                    layer = [(f,1),(g,-1)] if (subset >> i)&1 else [(g,1)]
                    temp = Counter()
                    for a,v in terms.items():
                        for b,w in layer:
                            temp[mul(a,b)] += v*w
                    terms = temp
                result.update(terms)
            assert {x: v for x,v in result.items() if v} == {expected:1}
        assert len(count) >= 3
        print("Rare-rank expansion passed on", sum(count.values()), "words.")

    def check_stops():
        """Compare all 3^6 partial inputs with the stopped prefix-row identity."""
        prog = [(rng.choice(ALL), rng.choice(ALL)) for _ in range(6)]
        n = len(prog)
        def step(row, i, coeff):
            # 2 M, 2 D or twice a deterministic transition.
            weights = {"M":(1,1), "D":(1,-1), 0:(2,0), 1:(0,2)}[coeff]
            new = Counter()
            for a, value in row.items():
                for f, w in zip(prog[i], weights):
                    if value*w:
                        new[mul(a, f)] += value*w
            return new
        paths = [{0:Counter({ID:1})}]
        for i in range(n):
            nxt = {}
            for s, row in paths[-1].items():
                nxt[s] = step(row,i,"M")
                nxt[s | (1 << i)] = step(row,i,"D")
            assert sum(v*v for row in nxt.values() for v in row.values()) == 4**(i+1)
            paths.append(nxt)
        count = 0
        for bits in product(("M",0,1), repeat=n):
            assigned = sum(1<<i for i, v in enumerate(bits) if v != "M")
            ones = sum(1<<i for i, v in enumerate(bits) if v == 1)
            expected = Counter({ID:1})
            for i,v in enumerate(bits):
                expected = step(expected,i,v)
            for h in (1,2,3,5,7):
                total = Counter()
                for i, level in enumerate(paths):
                    for s,row in level.items():
                        if s & ~assigned:
                            continue
                        if not ((i == n and pop(s)<h) or (pop(s)==h and s.bit_length()==i)):
                            continue
                        for j in range(i,n):
                            row = step(row,j,bits[j])
                        sign = (-1)**pop(s & ones)
                        for f,v in row.items():
                            total[f] += sign*v
                assert all(total[f] == expected[f] for f in set(total) | set(expected))
                count += 1
        print("Stopped prefix expansion passed on", count, "partial-input and degree pairs.")

    def check_halving():
        # Arbitrary unset set, chosen class, and contained subset on a small cube.
        n = 7
        words = range(1 << n)
        tests = 0
        for unset in words:
            for raw in words:
                ones = unset & raw
                zeros = unset ^ ones
                chosen = ones if pop(ones) >= pop(zeros) else zeros
                assert 2*pop(unset ^ chosen) <= pop(unset)
                s = chosen
                while s:
                    assert s & raw in (0,s)
                    tests += 1
                    s = (s-1) & chosen
        for n in list(range(1,81)) + [2**i+x for i in range(7,70) for x in (-1,0,1)]:
            for t in (1,2,8,16,128):
                L = (2*n-1).bit_length()
                A = L+t
                h = 8*A
                R = ((n+h-1)//h-1).bit_length()
                assert n <= h*(1<<R) and R <= L and (64*R*n << t) <= 2**(4*A)
        print("Halving and containment passed on all seven-bit masks and unset sets,",
              tests, "nonempty subevents.")

    def main():
        check_true_maxima()
        check_spectra()
        check_pairs()
        check_signed_contraction()
        checks = [check_light_segment(b) for b in (7,8)]
        print("Light-segment checks passed on", sum(x for x,y in checks),
              "records covering", sum(y for x,y in checks), "assignments.")
        check_block_replacement()
        check_stops()
        check_halving()
        print("PASS. Exact finite checks only. The uniform bounds are analytic.")


    main()


def group_blocks():
    """Exact, standalone finite checks for the paper. Python 3.8+, standard library."""
    from collections import Counter
    from fractions import Fraction as F
    from itertools import permutations, product
    from math import comb, factorial, isqrt
    import sys

    if not __debug__:
        sys.exit("Run without -O to enable assertions.")


    def pop(v):
        return bin(v).count("1")


    def bits(v):
        while v:
            b = v & -v
            yield b.bit_length() - 1
            v ^= b


    def subsets(v):
        t = v
        while True:
            yield t
            if not t:
                break
            t = (t - 1) & v


    def check_cuts():
        count = 0
        for r in range(1, 5):
            n = 1 << r
            for inv in (1, 2, 4):
                # p=1/inv, edge weight scaled by (2*inv)^r.
                w = [(2*inv - 1)**(r - pop(x)) for x in range(n)]
                cap1 = (2*inv)**r - w[0]
                caps = [0]*(1 << n)
                for side in range(1, (1 << n) - 1):
                    i = (side & -side).bit_length() - 1
                    rest = side ^ (1 << i)
                    c = caps[rest] + cap1 - 2*sum(w[i ^ j] for j in bits(rest))
                    caps[side] = c
                    assert c >= cap1
                    if not rest:
                        assert c == cap1
                    count += 1
                assert min(caps[1:-1]) == cap1
        print("cube cuts, all nontrivial sides through dimension four:", count)


    def cycle(n, *seq):
        out = list(range(n))
        for i, j in zip(seq, seq[1:]+seq[:1]):
            out[i] = j
        return tuple(out)


    class Group:
        """Right actions. Elements represented by indices, identity 0."""
        def __init__(self, name, n, even=False):
            ps = [v for v in permutations(range(n))
                  if not even or sum(v[i] > v[j] for i in range(n)
                                     for j in range(i+1, n)) % 2 == 0]
            self.name = name
            self.g = len(ps)
            assert self.g == factorial(n)//(2 if even else 1)
            index = {v: i for i, v in enumerate(ps)}
            self.tab = [[index[tuple(b[i] for i in a)] for b in ps] for a in ps]
            self.inv = [row.index(0) for row in self.tab]
            self.a = index[cycle(n, *(range(3 if even else 2)))]
            self.b = index[cycle(n, *range(n))]
            self.full = frozenset(range(self.g))
            assert self.closure([self.a, self.b]) == self.full
            assert self.tab[self.a][self.b] != self.tab[self.b][self.a]

        def closure(self, gens):
            gens = set(gens)
            S, stack = {0}, [0]
            while stack:
                row = self.tab[stack.pop()]
                for g in gens:
                    if row[g] not in S:
                        S.add(row[g])
                        stack.append(row[g])
            return frozenset(S)

        def lower_center(self):
            H = self.full
            t, inv = self.tab, self.inv
            seq = [len(H)]
            while True:
                K = self.closure(t[t[t[inv[x]][inv[y]]][x]][y] for x in H for y in self.full)
                seq.append(len(K))
                assert K <= H
                if K == H:
                    assert len(K) > 1  # lower central series does not reach 1
                    return seq
                H = K


    def conv(G, a, b):
        c = Counter()
        for i, x in a.items():
            row = G.tab[i]
            for j, y in b.items():
                c[row[j]] += x*y
        return +c


    def mass(a):
        return sum(a.values())


    def tv(a, b):
        u, v = mass(a), mass(b)
        assert u > 0 and v > 0
        return F(sum(abs(a.get(i, 0)*v - b.get(i, 0)*u) for i in set(a) | set(b)), 2*u*v)


    def spikes(G):
        # Independent masks and identical discarded values for each pair.
        # Count all four paired outputs using the number of retained bits.
        tests = 0
        for d in (1, 2, 3, 5, 8, 12, 20):
            for inv in (1, 2, 4, 16):
                one = F(1, 2**d)
                m = one*(1 - F(2*inv-1, 2*inv)**d)
                weights = [F(comb(d, k)*(inv-1)**(d-k), inv**d) for k in range(d+1)]
                both = sum(weights[k]*F(1, 2**(d+k)) for k in range(d+1))
                assert one - both == m
                prob = (1 - one - m, m, m, both)
                den = (2*inv)**d * (2**d)
                nums = [int(z*den) for z in prob]
                assert sum(nums) == den and min(nums) >= 0
                pair, single = {(0, 0): 1}, {0: 1}
                for i, h in enumerate([G.a, G.b]*2, 1):
                    C = Counter()
                    for (x, y), v in pair.items():
                        for u, w in enumerate(nums):
                            C[G.tab[x][h if u & 2 else 0], G.tab[y][h if u & 1 else 0]] += v*w
                    pair = +C
                    single = conv(G, single, {0: 2**d-1, h: 1})
                    assert mass(pair) == den**i
                    marg = Counter()
                    for (x, y), val in pair.items():
                        marg[x] += val
                        assert val == pair[y, x]
                    assert tv(single, marg) == 0
                    loss = 1 - F(sum(v for (x, y), v in pair.items() if x == y), den**i)
                    if i == 1:
                        assert loss == 2*m  # point row in (5)
                    if i % 2 == 0:
                        lam = m / G.g**5
                        assert (1 - F(1, G.g))*(1 - (1-lam)**(i//2)) <= loss <= 4*i*m
                        assert tv(single, Counter(G.full)) >= 1 - F(1, G.g) - i*one
                    tests += 1
        print(G.name, "lower central orders", G.lower_center(), "spike prefix checks", tests)


    # A factor is (ordered bit labels, value table). None denotes a fresh subgroup uniform.
    def lookup(f, x):
        I, table = f
        return table[sum(((x >> j) & 1) << i for i, j in enumerate(I))]


    def evaluate(G, word, x):
        v = 0
        for f in word:
            v = G.tab[v][lookup(f, x)]
        return v


    def normalize(G, word):
        out, c = [], 0
        for I, table in word:
            d = G.tab[c][table[0]]
            vals = tuple(G.tab[G.tab[c][v]][G.inv[d]] for v in table)
            assert vals[0] == 0
            if any(vals):
                out.append((I, vals))
            c = d
        return out, c


    def generators(G, word):
        return G.closure(a for I, table in word for a in table)


    def proxy(G, word, H, limit, aux):
        """Scaled cutoff. Record the auxiliary prefix at every full node."""
        if len(H) == 1:
            return []
        result, tail, pieces = [], [], 0
        for f in word:
            tail.append(f)
            if generators(G, tail) != H:
                continue
            child = generators(G, tail[:-1])
            assert child < H
            prefix = proxy(G, tail[:-1], child, limit, aux) + [f]
            assert generators(G, prefix) == H
            result.extend(prefix)
            tail = []
            pieces += 1
            if pieces == limit:
                aux.append((H, result))
                return [(None, tuple(sorted(H)))]
        K = generators(G, tail)
        assert K < H
        result.extend(proxy(G, tail, K, limit, aux))
        assert generators(G, result) == generators(G, word)
        return result


    def law(G, word, T, x):
        v = {0: 1}
        for f in word:
            I, vals = f
            if I is None:
                a = Counter(vals)
            else:
                free = T & sum(1 << i for i in I)
                a = Counter(lookup(f, (x & ~free) | y) for y in subsets(free))
            v = conv(G, v, a)
        return v


    def energy(G, word, H, cut):
        # Compactly index only the real labels used by the auxiliary expression.
        indices = sorted(i for I, _ in word if I is not None for i in I)
        assert len(set(indices)) == len(indices)
        m = len(indices)
        n = 1 << m
        W = [(None if I is None else tuple(indices.index(i) for i in I), tab)
             for I, tab in word]
        rows = [law(G, W, 0, x) for x in range(n)]
        scale = mass(rows[0])
        assert all(mass(row) == scale and set(row) <= H for row in rows)
        # Unnormalized Walsh transform of probability counts.
        spec = []
        for S in range(n):
            vals = [sum((-1 if pop(S & x) % 2 else 1)*rows[x].get(y, 0)
                        for x in range(n)) for y in H]
            spec.append(sum(v*v for v in vals))
        acc = F(0)
        for T in range(n):
            collision = 0
            for x in subsets((n-1) ^ T):
                v = law(G, W, T, x)
                checked = Counter()
                for y in subsets(T):
                    checked.update(rows[x | y])
                assert v == checked
                # For each dead assignment count equal ordered pairs of live completions.
                collision += sum(z*z for z in v.values())
            c = F(collision, n*(1 << pop(T))*scale*scale)
            walsh = F(sum(spec[S] for S in range(n) if not S & T), n*n*scale*scale)
            assert c == walsh  # (6), before subtracting the uniform contribution
            acc += c - F(1, len(H))
        d = max([len(I) for I, tab in W if I is not None] + [1])
        lam = F(1 - F(3, 4)**d, (1 << d)*len(H)**5)
        assert 0 <= acc/n <= (1-lam)**cut
        return n


    def mixed(G):
        a, b, t = G.a, G.b, G.tab
        d = t[a][b]
        # The first two tables have nontrivial baselines that cancel in normalization.
        W = [((5,), (d, t[a][d])),
             ((1,), (G.inv[d], t[G.inv[d]][a])),
             ((7, 3), (0, b, t[b][b], b)),
             ((0,), (0, a)), ((6,), (0, a)),
             ((2, 4), (0, t[b][b], b, 0)), ((), (d,))]
        norm, c = normalize(G, W)
        assert c == d
        assert all(evaluate(G, W, x) == t[evaluate(G, norm, x)][c] for x in range(256))
        aux = []
        out = proxy(G, norm, G.full, 2, aux)
        assert out == [(None, tuple(sorted(G.full)))] and len(aux) == 3
        assert sum(I is None for I, _ in aux[-1][1]) == 2
        masks = sum(energy(G, frag, H, 2) for H, frag in aux)
        short = proxy(G, norm[:5], G.full, 2, [])
        assert [I is None for I, _ in short] == [True, False, True]
        # Arbitrary ternary histories, fresh normalization, and the tree after restriction.
        checks = 0
        for T in range(256):
            for x in subsets(T ^ 255):
                restricted = []
                for I, vals in W:
                    J = tuple(i for i in I if T & (1 << i))
                    entries = tuple(lookup((I, vals), x | sum(((y >> j) & 1) << k
                                                             for j, k in enumerate(J)))
                                    for y in range(1 << len(J)))
                    restricted.append((J, entries))
                R, c = normalize(G, restricted)
                rebuilt = Counter(t[evaluate(G, R, y)][c] for y in subsets(T))
                assert rebuilt == law(G, W, T, x)
                aux = []
                shortened = proxy(G, R, G.full, 2, aux)
                # Conditional cost on this restricted word with all its remaining bits live.
                budget = sum(tv(law(G, pref, T, 0), Counter(H)) for H, pref in aux)
                assert tv(law(G, R, T, 0), law(G, shortened, T, 0)) <= budget
                checks += 1
        print(G.name, "mixed histories", checks, "auxiliary collision masks", masks)


    def sample_word(G):
        a, b, t = G.a, G.b, G.tab
        return [((3, 0), (a, b, t[a][b], 0)),
                ((5,), (b, a)),
                ((1, 4, 2), (0, a, t[b][a], b, t[a][b], 0, b, t[b][b]))]


    def signed_convolution(G, a, b):
        out = Counter()
        for i, v in a.items():
            for j, w in b.items():
                out[G.tab[i][j]] += v*w
        return {i: v for i, v in out.items() if v}


    def sign(x):
        return 1 - 2*(pop(x) % 2)


    def fourier(G):
        W = sample_word(G)
        n = 6
        end, spec = [0], {}
        for i, (I, table) in enumerate(W, 1):
            end.append(end[-1] | sum(1 << j for j in I))
            # Coefficients scaled by 2^(number of prefix bits).
            ys = [(x, evaluate(G, W[:i], x)) for x in subsets(end[i])]
            for S in subsets(end[i]):
                v = Counter()
                for x, y in ys:
                    v[y] += sign(S & x)
                spec[i, S] = {z: w for z, w in v.items() if w}
            assert sum(z*z for S in subsets(end[i]) for z in spec[i, S].values()) == len(ys)**2
        assert end[-1] == (1 << n)-1
        checks = 0
        for k in (1, 2, 3, 4, 6, 7):
            for T in range(1 << n):
                dead = end[-1] ^ T
                for x in subsets(dead):
                    ans = Counter()
                    for i in range(1, len(W)+1):
                        B = Counter()
                        for S in subsets(end[i] & dead):
                            if pop(S & end[i-1]) < k <= pop(S):
                                for z, val in spec[i, S].items():
                                    B[z] += val*sign(S & x)
                        suff = law(G, W[i:], T, x)
                        scale = 1 << pop(dead & ~end[i])
                        for z, val in signed_convolution(G, B, suff).items():
                            ans[z] += val*scale
                    for S in subsets(dead):
                        if pop(S) < k:
                            for z, val in spec[len(W), S].items():
                                ans[z] += val*sign(S & x)
                    actual = law(G, W, T, x)
                    assert {i: v for i, v in ans.items() if v} == {
                        i: v*(1 << pop(dead)) for i, v in actual.items()}
                    checks += 1
        print(G.name, "Fourier stopping identities", checks)


    def field_source(n, j, mod):
        # Integer histogram of all pairs of j-bit seeds.
        Q = 1 << j

        def mul(x, y):
            z = 0
            while y:
                if y & 1:
                    z ^= x
                y >>= 1
                x <<= 1
                if x & Q:
                    x ^= mod
            return z

        out = Counter()
        for x in range(Q):
            powers = [1]
            for _ in range(n-1):
                powers.append(mul(powers[-1], x))
            for y in range(Q):
                out[sum((pop(y & h) & 1) << i for i, h in enumerate(powers))] += 1
        assert mass(out) == Q*Q
        if n <= 8:
            assert max(abs(sum(v*sign(S & k) for k, v in out.items()))
                       for S in range(1, 1 << n)) <= (n-1)*Q
        return out


    def rounds():
        # Small example, not the asymptotic search table. One fresh field mask and
        # assignment per round. A zero mask bit means live. All weights are exact.
        src = field_source(6, 3, 0b1011)
        trans = {}
        for S in range(64):
            step = Counter()
            for mask, m in src.items():
                for x, v in src.items():
                    step[S & ~mask, x & mask & S] += m*v
            trans[S] = step
        dist = {(63, 0): 1}
        fair = []
        for i in range(4):
            law0 = Counter()
            for (S, x), weight in dist.items():
                assert not S & x
                for y in subsets(S):
                    law0[x | y] += weight*(64 >> pop(S))
            assert mass(law0) == 64*4096**i
            fair.append(law0)
            if i == 3:
                break
            nxt = Counter()
            for (S, x), weight in dist.items():
                for (T, y), count in trans[S].items():
                    nxt[T, x | y] += weight*count
            dist = nxt
        final = Counter()
        for (S, x), v in dist.items():
            final[x] += v
        survivors = F(sum(v for (S, x), v in dist.items() if S), mass(dist))
        assert tv(final, fair[-1]) <= survivors
        assert mass(final) == 2**36 and tv(fair[0], Counter(range(64))) == 0
        return fair, final, survivors


    def order_check(G, params):
        fair, final, survivors = params
        W = sample_word(G)
        answers = [evaluate(G, W, x) for x in range(64)]
        assert len(set(answers)) > 1
        worst, count = F(0), 0
        for perm in permutations(range(6)):
            target = [answers[sum(((x >> j) & 1) << i for i, j in enumerate(perm))]
                      for x in range(64)]
            events = []
            for dist in fair + [final]:
                out = Counter()
                for x, v in dist.items():
                    out[target[x]] += v
                events.append(out)
            assert tv(events[0], Counter(answers)) == 0
            assert tv(events[-1], events[-2]) <= survivors
            total = tv(events[0], events[-1])
            assert total <= sum(tv(x, y) for x, y in zip(events, events[1:]))
            worst = max(worst, total)
            count += 1
        assert 0 < worst < 1
        print(G.name, "scaled 36-bit seed experiment, label orders", count, "max product TV", worst)


    def parameters():
        # Use exponent comparisons. Never instantiate the enormous fields, rows or n.
        cases = 0
        for g, C, a, ell in product((2, 6, 60, 120), (1, 3, 1000),
                                   (1, 10, 101), (1 << 21, 1 << 23)):
            q = g**4
            B = (q-1).bit_length()
            M = 256*(B+1)
            A = a+10
            kap = (C+4)*(B+1)
            P = 16*(A+kap+B+2)
            P1 = 16*(P+10+kap+B+2)
            s = 2*ell//M
            assert ell >= 2*M and (s-1)*M >= ell
            assert (q**5*P1*ell).bit_length() <= s-1
            assert (2*max(C, A)*ell).bit_length() <= ell-1
            assert (3*s+2)*B+s <= ell//16
            assert (M*(kap+P+10)).bit_length() <= ell
            for E, delta_exp in ((A, P), (P+10, P1)):
                assert delta_exp*ell >= 2*(kap+E)*ell + B + 6
            # H0 >= D0, s*K0, m and each summand after (10) is below 1/2.
            t = ell//4
            m = (4*P1+20)*ell
            assert t >= (100*(q+1)**3).bit_length() + ell//16+1 + max(
                (m+s+1).bit_length(), s+1)+1
            assert t >= s.bit_length()+ell//16 and t >= m.bit_length()
            assert 1+2*(P1+1)*ell + 3*t < m-1
            assert (2+2*(P1+1)*ell).bit_length() <= t
            j = 64*(P+1)*ell
            m1 = 256*(P+1)*(kap+2)*ell**2
            assert m1 >= (kap+1)*ell*j + (P+5)*ell
            assert m1 >= (2*kap+1)*ell + s*s + 2
            assert M*(kap+C+P+10)*s >= (kap+C+P+10)*ell
            cases += 1
        print("large-scale integer budget checks", cases)



    def spread(v):
        return sum(abs(x-y) for i, x in enumerate(v) for y in v[:i])


    def spread_and_parity(G):
        # (22), with normalized arbitrary tables and signed rows.
        t = G.tab
        n = G.g
        tables = [v for _, v in sample_word(G)]
        rows = [tuple((i*i+j*i+3*j) % 11 - 5 for i in range(n)) for j in range(11)]
        trials = 0
        for v, vals in product(rows, tables):
            images = [tuple(v[t[i][G.inv[h]]] for i in range(n)) for h in vals]
            r = len(images)
            mu = tuple(map(sum, zip(*images)))  # scaled by r
            loss = r*spread(v) - spread(mu)
            assert sum(sum(abs(r*z-u) for z, u in zip(x, mu)) for x in images) <= 2*r*loss
            for S in range(1, r):
                level = sum(abs(sum(sign(x & S)*col[x] for x in range(r))) for col in zip(*images))
                assert level <= 2*loss
                trials += 1
        # Expansion of the indicator of a substituted exceptional input,
        # including averaging under a correlated law instead of a fair law.
        src = field_source(6, 3, 0b1011)
        W = sample_word(G)
        mask = sum(1 << i for i in W[-1][0])
        direct = Counter()
        expanded = Counter()
        for x, count in src.items():
            direct[evaluate(G, W, x)] += count
            for pattern in subsets(mask):
                y = evaluate(G, W, (x & ~mask) | pattern)
                for S in subsets(mask):
                    expanded[y] += count*sign(S & (x ^ pattern))
        assert {k: v for k, v in expanded.items() if v} == {k: 8*v for k, v in direct.items()}
        print(G.name, "table spread inequalities", trials, "exceptional parity expansion PASS")


    def shifted_masks():
        # Field F4 with z^2=z+1. Four labels are the polynomials 0,1,Z,Z+1.
        mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
        values = [tuple(mul[a][y] ^ b for y in (0, 1, x, x ^ 1))
                  for x, a, b in product(range(4), repeat=3)]
        inc = field_source(6, 5, 0b100101)
        assert max(abs(sum(z*sign(S & i) for i, z in inc.items())) for S in range(1, 64))*4 <= mass(inc)
        kernel = [[inc[u ^ v] for v in range(64)] for u in range(64)]
        cases = 0
        for targets in product(range(-1, 4), repeat=4):
            # -1 is an untested coordinate.
            r = sum(y >= 0 for y in targets)
            if not r:
                continue
            miss = [i for i, v in enumerate(values) if all(x != y for x, y in zip(v, targets))]
            gamma = 1 - F(len(miss), 64)
            assert gamma >= F(r, 4+2*r)
            submatrix = [[kernel[u][v] for v in miss] for u in miss]
            state = [1]*len(miss)
            steps = 6
            for _ in range(steps - 1):
                state = [sum(map(int.__mul__, row, state)) for row in submatrix]
            prob = F(sum(state), 64*mass(inc)**(steps-1))
            assert prob <= (1 - F(3, 4)*gamma)**(steps-1)
            assert prob <= F(3, 4)**r
            cases += 1
        # Four distinct label-round pairs with two successful trial choices each.
        # A slightly perturbed uniform 16-bit seed has bias exactly 2/65536 here.
        master = [256]*256
        master[0] += 1
        master[1] -= 1
        bias = max(abs(sum(z*sign(x & S) for x, z in enumerate(master))) for S in range(1, 256))
        assert bias == 2
        pairs = [(u, v) for u in range(4) for v in range(u)]
        nom = 0
        for events in product(pairs, repeat=4):
            nominated = {sum(y << (2*i) for i, y in enumerate(t)) for t in product(*events)}
            assert len(nominated) == 16
            actual = sum(master[x] for x in nominated)
            assert actual <= 16*(256 + bias)
            nom += 1
        print("shifted affine masks with walk", cases, "shared-string nomination checks", nom)


    def power_checks():
        stages = 0
        for g, a, ell in product((2, 6, 60, 120), (1, 11), (1 << 21, 1 << 22)):
            q = (2*g**4)**2
            B = (q-1).bit_length()
            c = 8*(B+1)
            s = ell//(128*(B+1))
            J = a+12
            def F0(j):
                return 16*(j+c+B+10)
            prec = F0(F0(F0(J)+8)+16)
            R0 = 16*(F0(J)+1)
            # Use L=2^ell. Work only with exponents for the very large quantities.
            den = 1024 * (B + 1)
            # Exact test for (D+1)**den <= 2**ell on this dyadic grid.
            # D >= 2*den gives 1 < (1+1/D)**den <= exp(1/2) < 2.
            def needs_more(D):
                assert D >= 2*den and D & (D-1) == 0
                return (D.bit_length()-1)*den < ell

            Dmax = ell
            while needs_more(Dmax):
                Dmax *= 2
            assert not needs_more(Dmax)
            assert Dmax == ell or needs_more(Dmax//2)
            assert Dmax**4 <= 1 << s and 2*Dmax.bit_length() <= ell
            assert (q**5*prec*Dmax).bit_length() <= 2*s-1
            assert (4*s+2)*B+s <= ell//16
            assert (200*(q+1)**3).bit_length() + ell//16+1 + (
                (4*prec+20)*Dmax+s+(1 << s)+1).bit_length() <= ell//4
            D, stage_cost = Dmax, F(0)
            while D >= 2*ell:
                assert (R0*D).bit_length() <= D//2
                assert (D//s).bit_length() <= ell//16
                for m in (ell, min(D, isqrt(ell**3-1)+1), D):
                    r = D//s
                    assert 2*r*s >= D
                    z = (8*(c+J+10)*m + s-1)//s
                    assert 2*c*m*r-z*r*s <= -2*(J+5)*D
                    z = (16*(c+J+10)*m + s-1)//s
                    assert 2*(c+1)*m*r-z*r*s <= -2*(J+5)*D
                stage_cost += F(1, ell) + F(ell, D)
                stages += 1
                D //= 2
            assert stage_cost <= 2
        assert stages == 1744
        print("power-range dyadic stage checks", stages)



    def mini_search():
        # Scaled 8x8 table search. Checking every one- and two-bit projection in TV
        # also checks all mask misses, simultaneous hits and arbitrary products there.
        # The short list here is stronger than just checking the parity of each pair.
        Q = 8
        seeds = field_source(Q*Q, 7, 0b10000011)  # x^7+x+1
        order = [(i, j) for i in range(Q) for j in range(i, Q)]
        for attempt, word in enumerate(seeds, 1):
            cols = [sum(((word >> (Q*r+i)) & 1) << r for r in range(Q)) for i in range(Q)]
            ok = True
            for i, j in order:
                if i == j:
                    err = F(abs(pop(cols[i])-4), 8)
                else:
                    a, b = cols[i], cols[j]
                    counts = (pop(a & b), pop(a & ~b), pop(b & ~a), Q-pop(a | b))
                    err = F(sum(abs(n-2) for n in counts), 16)
                if err > F(1, 4):
                    ok = False
                    break
            if ok:
                print("scaled candidate table search, distinct candidates visited", attempt,
                      "projection tests", len(order))
                return
        raise AssertionError("scaled table search exhausted")


    def main():
        check_cuts()
        mini_search()
        params = rounds()
        for G in (Group("S3", 3), Group("A5", 5, True), Group("S5", 5)):
            spikes(G)
            mixed(G)
            fourier(G)
            order_check(G, params)
            spread_and_parity(G)
        shifted_masks()
        parameters()
        power_checks()
        print("PASS")



    main()


def transformation_blocks():
    """Exact finite controls for the hidden-table argument. Standard library only.

    Run with python3 verify.py. Counts in this file are integers unless Fraction
    is explicitly used. No random samples, external inputs or network access.
    The asymptotic estimates in the paper are analytic.
    """

    from collections import Counter, defaultdict
    from fractions import Fraction as F
    from itertools import combinations, permutations, product
    from math import comb, factorial

    if not __debug__:
        raise SystemExit("Run with assertions enabled (omit -O).")

    Q = (0, 1, 2)
    T = tuple(product(Q, repeat=3))
    INDEX = {v: i for i, v in enumerate(T)}
    I = INDEX[Q]
    X = INDEX[(1, 0, 2)]
    RANK = tuple(len(set(v)) for v in T)
    P = tuple(i for i in range(27) if RANK[i] == 3)
    TWO = tuple(i for i in range(27) if RANK[i] == 2)
    SING = tuple(i for i in range(27) if RANK[i] < 3)
    MUL = tuple(tuple(INDEX[tuple(b[j] for j in a)] for b in T) for a in T)
    INV = {g: next(h for h in P if MUL[g][h] == I) for g in P}
    MISS = {f: next(x for x in Q if x not in T[f]) for f in TWO}
    ONE = {f: next(x for x in Q if T[f].count(T[f][x]) == 1) for f in TWO}
    SETS = tuple(frozenset(u) for k in (1, 2) for u in combinations(Q, k))
    BITS = tuple(product((0, 1), repeat=2))


    def compose(seq):
        ans = I
        for f in seq:
            ans = MUL[ans][f]
        return ans


    def subsets(seq):
        seq = tuple(seq)
        for r in range(len(seq) + 1):
            yield from combinations(seq, r)


    def listing(u, cut):
        pair = tuple(x for x in Q if x != u)
        if u in cut and len(cut) == 2 and pair[0] in cut:
            return pair[::-1]
        return pair


    def flip(f, source, target):
        image = tuple(T[f][x] for x in source)
        assert image in (target, target[::-1])
        return int(image != target)


    def serial_and_enumeration():
        assert Counter(RANK) == {1: 3, 2: 18, 3: 6}
        hits = Counter()
        for a, b, c, d in product(range(27), repeat=4):
            vals = (MUL[a][c], MUL[a][d], MUL[b][c], MUL[b][d])
            if vals.count(I) >= 3:
                hits[vals] += 1
        assert hits == {(I,) * 4: 6}
        # Normalize by postcomposing every entry with the inverse of the
        # first permutation. Retain every label position and multiplicity.
        normal = Counter()
        counts = Counter()
        for table in product(range(27), repeat=4):
            skips = [f for f in table if RANK[f] == 3]
            if len(skips) == 4 or len(set(skips)) < 2:
                continue
            counts[len(skips)] += 1
            g = INV[skips[0]]
            normal[tuple(MUL[f][g] for f in table)] += 1
        assert counts == {2: 79380, 3: 17640}
        assert len(normal) == 16170 and set(normal.values()) == {6}

        # A three-mixed-slot interval. The right endpoint may have any
        # singleton fiber c. Each possible incoming missing set is tested.
        clean = rectangles = paths = 0
        for table in normal:
            sing = tuple(f for f in table if RANK[f] < 3)
            if any(RANK[f] == 1 for f in sing):
                continue
            perm = tuple(f for f in table if RANK[f] == 3)
            for left in SETS:
                if any(ONE[f] in left for f in sing):
                    continue
                out = {MISS[f] for f in sing}
                out.update(T[g][u] for g in perm for u in left)
                if len(out) == 3:
                    continue
                clean += 1
                # Mandatory checks for every possible right rank-two choice.
                for right in TWO:
                    if ONE[right] in out:
                        continue
                    matrix = {}
                    end = listing(MISS[right], ())
                    last = {flip(right, listing(v, out), end) for v in out}
                    assert len(last) == 1
                    for f in table:
                        mid = set()
                        for u in left:
                            v = T[f][u] if RANK[f] == 3 else MISS[f]
                            before = listing(u, left)
                            mid.add(flip(f, before, listing(v, out)))
                            actual = flip(MUL[f][right], before, end)
                            assert actual == (next(iter(mid)) ^ next(iter(last)))
                            matrix[u, f] = actual
                            paths += 1
                        assert len(mid) == 1
                    for u, v in combinations(left, 2):
                        for f, g in combinations(perm, 2):
                            if f != g:
                                assert matrix[u, f] ^ matrix[v, f] == matrix[u, g] ^ matrix[v, g]
                                rectangles += 1
        assert min(clean, rectangles, paths) > 0
        print("serial quadruples", 27**4, "three-I hits", sum(hits.values()),
              "mixed tables with distinct skips", sum(counts.values()), "normalized", len(normal))
        print("clean contexts", clean, "paths", paths, "distinct-skip rectangles", rectangles)


    def exposure():
        # Condition on exactly which digits were exposed. Check E U^2 by
        # mask, which proves the inequality coefficientwise in Bernstein form.
        mask_count = 0
        partial = 0
        for pattern in product((0, 1), repeat=4):  # 1 is a skip
            u = F(sum(pattern), 4)
            for mask in BITS:
                possible = [x if keep else None for keep, x in zip(mask, (0, 0))]
                mean = square = anchor = F(0)
                revealed = [j for j in range(2) if mask[j]]
                for vals in product((0, 1), repeat=sum(mask)):
                    given = dict(zip(revealed, vals))
                    vals_left = [s for bits, s in zip(BITS, pattern)
                                 if all(bits[j] == x for j, x in given.items())]
                    U = F(sum(vals_left), len(vals_left))
                    wt = F(1, 2**sum(mask))
                    mean += wt * U
                    square += wt * U * U
                    anchor += wt * (sum(mask) == 2 and U == 0)
                    partial += (sum(mask) == 1)
                    mask_count += 1
                assert mean == u and square <= u
                if not any(mask) and u < 1:
                    assert square == u*u <= u * F(3, 4)
                assert anchor == ((1-u) if all(mask) else 0)
        assert mask_count == 16*9 and partial == 16*4
        walsh = [sum(s*(-1)**(a*x + b*y) for s, (x, y) in zip((1, 1, 1, -1), BITS))
                 for a, b in BITS]
        assert F(sum(map(abs, walsh)), 4) == 2
        print("skip masks with values", mask_count, "one-digit cases", partial, "Walsh norm", 2)


    def generated(gs):
        seen = {I}
        todo = [I]
        while todo:
            i = todo.pop()
            for g in gs:
                j = MUL[i][g]
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
        return frozenset(seen)


    def phi(v):
        return sum(abs(i-j) for i, j in combinations(v, 2))


    def groups():
        # Any support containing I in S3. This also includes supports of
        # arities larger than two. Check strict contraction by connectivity
        # of the graph of pairwise translation differences.
        supports = [tuple(s) for s in subsets(P) if I in s and len(s) > 1]
        pairs = 0
        for a, b in product(supports, repeat=2):
            g, h = generated(a), generated(b)
            joint = generated(a+b)
            ab = {MUL[x][y] for x in a for y in b}
            assert I in ab and generated(ab) == joint
            assert generated({MUL[x][INV[y]] for x in ab for y in ab}) == joint
            if len(joint) < 6:
                assert g == h == joint and len(g) in (2, 3)
            pairs += 1
        # Support growth for every one-step permutation multiset of size 1..4.
        supports_checked = 0
        for size in range(1, 5):
            for table in product(P, repeat=size):
                for S in SETS + (frozenset(Q),):
                    images = [{T[f][x] for x in S} for f in table]
                    U = set.union(*images)
                    assert len(U) >= len(S)
                    if len(U) == len(S):
                        assert all(z == U for z in images)
                    else:
                        assert min(sum(y in z for z in images) for y in U) >= 1
                    supports_checked += 1
        # (4) on all regular S3 four-entry tables up to reordering the
        # equiprobable alternatives, and on every ternary signed row.
        from itertools import combinations_with_replacement
        tests = 0
        trans = [[P.index(MUL[i][INV[f]]) for i in P] for f in P]
        for row in product((-1, 0, 1), repeat=6):
            rows = [tuple(row[i] for i in p) for p in trans]
            distances = [[sum(abs(x-y) for x, y in zip(a, b)) for b in rows] for a in rows]
            ph = 4*phi(row)
            for a, b, c, d in combinations_with_replacement(range(6), 4):
                total = [x+y+z+w for x, y, z, w in zip(rows[a], rows[b], rows[c], rows[d])]
                deficit = ph-phi(total)
                diameter = max(distances[a][b], distances[a][c], distances[a][d],
                               distances[b][c], distances[b][d], distances[c][d])
                assert 4*diameter <= 2*4*36*deficit
                tests += 1
        print("group support pairs", pairs, "point-support transitions", supports_checked,
              "regular-row bounds", tests)


    # Sparse signed monoid algebra. Right multiplication is faithful already
    # on the identity row, so equality here verifies all 27 regular rows.
    def add(dst, src, scale=1):
        for f, v in src.items():
            t = dst.get(f, 0) + v*scale
            if t:
                dst[f] = t
            elif f in dst:
                del dst[f]


    def multiply(a, b):
        out = {}
        for f, u in a.items():
            for g, v in b.items():
                j = MUL[f][g]
                out[j] = out.get(j, 0) + u*v
        return {j: v for j, v in out.items() if v}


    def chain(seq):
        acc = {I: 1}
        for factor in seq:
            acc = multiply(acc, factor)
        return acc


    def codegate(f, missing):
        # A code listing also covers rank one, where both decoder inputs agree.
        if RANK[f] == 1:
            return T[f][:2]
        return listing(MISS[f], missing)


    def raw_arcs(seq, positions):
        active = [0] + [j for j in range(1, len(positions)-1)
                        if RANK[seq[positions[j]]] < 3] + [len(positions)-1]
        return tuple(zip(active, active[1:]))


    class Word:
        """Use full independent assignments to find bad arcs and all safe paths."""
        def __init__(self, tables):
            self.tables = tables
            self.n = len(tables)
            self.pos = [-1] + [k for k, table in enumerate(tables)
                               if any(RANK[f] < 3 for f in table)] + [self.n]
            self.last = len(self.pos)-1
            self.cells = [()] + [tuple(range(i+1, min(j+1, self.n)))
                                 for i, j in zip(self.pos, self.pos[1:])]
            self.data = []
            bad = Counter()
            mass = Counter()
            # Keep exact multiplicities even for repeated table entries.
            for nums in product(range(4), repeat=self.n):
                seq = tuple(t[b] for t, b in zip(tables, nums))
                arcs = raw_arcs(seq, self.pos)
                self.data.append((nums, seq, arcs))
                mass.update(arcs)
                for i, j in arcs:
                    if i and j != self.last:
                        if RANK[compose(seq[self.pos[i]:self.pos[j]+1])] == 1:
                            bad[i, j] += 1
            self.unsafe = {a for a in mass if not a[0] or a[1] == self.last or
                           any(a[0] <= i < j <= a[1] for i, j in bad)}
            self.safe = set(mass)-self.unsafe
            self.mass = mass
            self.bad = bad
            assert all(bad[a]*4**4 >= mass[a] for a in bad)
            assert sum(mass[a] for a in self.unsafe if a[0] and a[1] != self.last) <= \
                16*sum(mass[a] for a in bad)
            # cut k is just before physical slot k
            self.cuts = [set() for _ in range(self.n+1)]
            for _, seq, arcs in self.data:
                for i, j in arcs:
                    if (i, j) not in self.safe:
                        continue
                    z = MISS[seq[self.pos[i]]]
                    for k in range(self.pos[i]+1, self.pos[j]+1):
                        self.cuts[k].add(z)
                        if k < self.pos[j]:
                            z = T[seq[k]][z]
            assert max(map(len, self.cuts)) <= 2
            self.sign = {}
            for _, seq, arcs in self.data:
                for i, j in arcs:
                    if (i, j) not in self.safe:
                        continue
                    u = MISS[seq[self.pos[i]]]
                    for k in range(self.pos[i]+1, self.pos[j]+1):
                        f = seq[k]
                        v = T[f][u] if k < self.pos[j] else MISS[f]
                        b = flip(f, listing(u, self.cuts[k]), listing(v, self.cuts[k+1]))
                        assert self.sign.setdefault((k, f), b) == b
                        u = v
            self.terms = set()
            self.examples = []
            self.anchor_checks = 0
            self.replaced = 0
            for nums, seq, arcs in self.data:
                self.examples.append(self.expand(nums, seq, arcs))

        def listing_at(self, seq, idx):
            k = self.pos[idx]
            return codegate(seq[k], self.cuts[k+1])

        def actual(self, seq, i, j):
            dec = (self.listing_at(seq, i) + (0,)) if i else Q
            stop = self.pos[j] + 1
            u = compose(seq[self.pos[i]+1:stop])
            dest = self.listing_at(seq, j) if j != self.last else Q
            result = tuple(dest.index(T[u][x]) for x in (dec[:2] if i else dec))
            return INDEX[result+(2,)] if i else INDEX[result]

        @staticmethod
        def clusters(chosen):
            groups = []
            for i, j in chosen:
                if groups and groups[-1][-1] == i:
                    groups[-1] += (j,)
                else:
                    groups.append((i, j))
            return tuple(groups)

        def pieces(self, cs):
            cursor = 0
            for cluster in cs:
                if cursor < cluster[0]:
                    yield ("gap", cursor, cluster[0]-1)
                yield ("cluster", cluster)
                cursor = cluster[-1]+1
            if cursor <= self.last:
                yield ("gap", cursor, self.last)

        def expand(self, nums, seq, arcs):
            signs = tuple(X if self.sign.get((k, f), 0) else I for k, f in enumerate(seq))
            base = tuple(compose(signs[k] for k in cell) for cell in self.cells)
            actual = {a: self.actual(seq, *a) for a in arcs}
            target = compose(seq)
            assert compose(actual.values()) == target
            delta = {}
            for i, j in arcs:
                b = compose(base[i+1:j+1])
                y = actual[i, j]
                if (i, j) in self.safe:
                    assert y == b
                else:
                    delta[i, j] = {y: 1, b: -1} if y != b else {}
            cache = {}
            total = {}
            for chosen in subsets(delta):
                cs = self.clusters(chosen)
                pieces = tuple(self.pieces(cs))
                self.terms.add(pieces)
                for key in pieces:
                    if key not in cache:
                        if key[0] == "gap":
                            _, i, j = key
                            cache[key] = {compose(base[i:j+1]): 1}
                        else:
                            c = key[1]
                            cache[key] = chain([{base[c[0]]: 1}] +
                                               [delta[a] for a in zip(c, c[1:])])
                add(total, chain(cache[k] for k in pieces))
            assert total == {target: 1}
            return nums, seq, arcs, base, target, cache


        def conditional(self, mask):
            # Mask digits are specified per slot. Tensor sums are evaluated
            # from marginal averages, including zero for inactive clusters.
            classes = defaultdict(list)
            for e in self.examples:
                classes[tuple(k & b for k, b in zip(mask, e[0]))].append(e)
            keys = {k for t in self.terms for k in t}
            for fixed, rows in classes.items():
                N = len(rows)
                assert N == 2**sum(2-bin(b).count("1") for b in mask)
                direct = Counter(e[4] for e in rows)
                means = {}
                for key in keys:
                    acc = {}
                    for _, _, arcs, base, _, cache in rows:
                        if key[0] == "gap":
                            i, j = key[1:]
                            gate = compose(base[i:j+1])
                            acc[gate] = acc.get(gate, 0)+1
                        else:
                            c = key[1]
                            if all(a in arcs for a in zip(c, c[1:])):
                                add(acc, cache[key])
                    means[key] = {k: F(v, N) for k, v in acc.items()}
                check = {}
                for term in self.terms:
                    add(check, chain(means[key] for key in term), N)
                assert check == direct

                active = Counter(a for e in rows for a in e[2] if a in self.unsafe)
                counts = [sum(a in self.unsafe for a in e[2]) for e in rows]
                for r in range(1, self.last+1):
                    factorial_sum = sum(comb(k, r) for k in counts)
                    assert factorial_sum*factorial(r)*N**(r-1) <= (4*sum(counts))**r
                marks = {k for (i, j) in active for k in range(i, j+1) if 0 < k < self.last}
                # A true anchor requires both digits, even for duplicate letters.
                anchors = [i for i in range(1, self.last) if mask[self.pos[i]] == 3
                           and RANK[rows[0][1][self.pos[i]]] < 3]
                live = [(i, j) for i, j in zip(anchors, anchors[1:])
                        if not marks.intersection(range(i, j+1))]
                for _, seq, _, base, target, _ in rows:
                    self.anchor_checks += 1
                    gates = list(seq)
                    for i, j in live:
                        self.replaced += 1
                        a, b = self.pos[i], self.pos[j]
                        left, right = self.listing_at(seq, i), self.listing_at(seq, j)
                        assert len(set(left)) == len(set(right)) == 2
                        pre = INV[INDEX[left+(MISS[seq[a]],)]]
                        post = INDEX[right+(MISS[seq[b]],)]
                        signs = [X if self.sign.get((k, seq[k]), 0) else I
                                 for k in range(a+1, b+1)]
                        assert compose(signs) == compose(base[i+1:j+1])
                        signs[0] = MUL[pre][signs[0]]
                        signs[-1] = MUL[signs[-1]][post]
                        gates[a+1:b+1] = signs
                        assert all(RANK[f] == 3 for f in signs)
                    assert compose(gates) == target
            return len(classes)


    def words():
        f, g, h = [INDEX[t] for t in ((0, 0, 2), (2, 2, 1), (0, 2, 0))]
        r, s = [INDEX[t] for t in ((1, 2, 0), (0, 2, 1))]
        y = INDEX[(1, 1, 1)]
        clean = (I, X, f, g)
        boundary = (f, g, f, g)
        pure = (I, r, s, X)
        mixed = (s, h, I, g)
        killer = (y, r, h, X)
        examples = (
            ([boundary, clean, (I, X, X, I), clean, clean, boundary],
             [(0, 0, 0, 0, 0, 0), (3, 3, 2, 1, 3, 3), (0, 3, 0, 0, 3, 0)]),
            ([pure, mixed, clean, killer, pure], [(0,)*5, (1, 2, 3, 1, 2)]),
            ([clean, mixed, killer, clean, mixed], [(0,)*5, (0, 3, 1, 2, 0)]),
            ([pure, pure], [(0, 0), (1, 2)]),
            ([(I, I, I, f), (I, I, I, h), (s, I, y, g)], [(1, 2, 3)]),
        )
        totals = Counter()
        max_terms = 0
        for tabs, masks in examples:
            w = Word(tabs)
            for mask in masks:
                totals["classes"] += w.conditional(mask)
            totals["full"] += len(w.data)
            totals["safe"] += len(w.safe)
            totals["bad"] += len(w.bad)
            totals["replaced"] += w.replaced
            totals["checks"] += w.anchor_checks
            max_terms = max(max_terms, len(w.terms))
        assert min(totals.values()) > 0 and max_terms >= 16
        print("word assignments", totals["full"], "safe arcs", totals["safe"], "bad arcs",
              totals["bad"], "most expansion terms", max_terms, "conditional laws", totals["classes"])
        print("anchor comparisons", totals["checks"], "pieces replaced", totals["replaced"])

        # Every ordered layout of three ordered hidden pairs with no repeats.
        # The positional membership is varied independently of the table order.
        tabs = (clean, mixed, killer)
        ref = Counter(compose(v) for v in product(*tabs))
        laws = {tuple(sorted(Counter(compose(v) for v in product(*t)).items()))
                for t in permutations(tabs)}
        assert len(laws) > 1 and {RANK[k] for k in ref} == {1, 2, 3}
        cases = 0
        for ordering in permutations(range(6)):
            observed = Counter()
            for word in range(64):
                idx = [2*((word >> x) & 1)+((word >> y0) & 1)
                       for x, y0 in zip(ordering[::2], ordering[1::2])]
                observed[compose(t[k] for t, k in zip(tabs, idx))] += 1
                cases += 1
            assert observed == ref
        print("ordered pair layouts", factorial(6), "labeled evaluations", cases,
              "different laws from ordering the three tables", len(laws))


    def fields():
        # Toy version of the two-field primitive with degrees 3 and 6.
        def mul(x, y, mod):
            ans = 0
            while y:
                if y & 1:
                    ans ^= x
                x <<= 1
                if x >= 1 << (mod.bit_length()-1):
                    x ^= mod
                y >>= 1
            return ans

        for mod in (0b1011, 0b1000011):
            universe = set(range(1 << (mod.bit_length()-1)))
            for x in universe-{0}:
                assert {mul(x, u, mod) for u in universe} == universe

        def evaluate(i, t):
            val = 0
            for b in bin(i)[2:]:
                val = mul(val, t, 0b1011) ^ int(b)
            return val

        for i, j in combinations(range(32), 2):
            assert sum(evaluate(i, t) == evaluate(j, t) for t in range(8)) <= (i ^ j).bit_length()-1
        # All biases for the small-bias layer after an injective hash.
        parity_counts = [0]*256
        for u in range(64):
            powers = [1]
            for _ in range(7):
                powers.append(mul(powers[-1], u, 0b1000011))
            for v in range(64):
                vector = sum((mul(v, power, 0b1000011) & 1) << i for i, power in enumerate(powers))
                parity_counts[vector] += 1
        for parity in range(1, 256):
            diff = sum(cnt*(-1)**bin(x & parity).count("1") for x, cnt in enumerate(parity_counts))
            assert 0 <= diff <= (parity.bit_length()-1)*64
        print("two-field example", 496, "index pairs and", 255, "nonempty parities")



    serial_and_enumeration()
    exposure()
    groups()
    words()
    fields()
    print("PASS: exact finite controls only")


def powering():
    """Finite exact checks for the constructions and obstructions. Python 3.8+, no packages."""
    from collections import Counter, defaultdict
    from fractions import Fraction as F
    from itertools import combinations, permutations, product
    from math import comb
    from random import Random

    if not __debug__:
        raise RuntimeError("Run without -O so the checks are enabled.")

    rng = Random(11308)


    def wt(x):
        return bin(x).count("1")


    def par(x):
        return wt(x) & 1


    def subsets(mask):
        x = mask
        while True:
            yield x
            if not x:
                return
            x = (x - 1) & mask


    def rank(rows):
        piv = {}
        for x in rows:
            while x:
                p = x.bit_length()
                if p not in piv:
                    piv[p] = x
                    break
                x ^= piv[p]
        return len(piv)


    def mul(a, b):
        z = 0
        while b:
            if b & 1:
                z ^= a
            a <<= 1
            b >>= 1
        return z


    def divmod2(a, b):
        v = 0
        while a.bit_length() >= b.bit_length():
            k = a.bit_length() - b.bit_length()
            a ^= b << k
            v ^= 1 << k
        return v, a


    def rem(a, b):
        return divmod2(a, b)[1]


    def modpoly(j):
        for f in range((1 << j) + 1, 1 << (j + 1), 2):
            if all(rem(f, d) for d in range(2, 1 << (j // 2 + 1))):
                return f
        raise AssertionError("No modulus")


    def cols(n, j):
        f = modpoly(j)
        for x in range(1 << j):
            c = [1]
            for _ in range(1, n):
                c.append(rem(mul(c[-1], x), f))
            yield c


    def dotrow(c, y):
        return sum(par(y & t) << i for i, t in enumerate(c))


    def raw(n, j):
        return Counter(dotrow(c, y) for c in cols(n, j) for y in range(1 << j))


    def sums(c):
        a = [0]
        for t in c:
            a += [u ^ t for u in a]
        return a


    def walsh(a):
        a = list(a)
        k = 1
        while k < len(a):
            for i in range(0, len(a), 2 * k):
                for p in range(i, i + k):
                    a[p], a[p + k] = a[p] + a[p + k], a[p] - a[p + k]
            k *= 2
        return a


    def zeta(a):
        a = list(a)
        k = 1
        while k < len(a):
            for i in range(len(a)):
                if i & k:
                    a[i] += a[i ^ k]
            k <<= 1
        return a


    def root_checks():
        # Direct evaluation of C, including independent two-bit field masks.
        for n, j in [(10, 5), (12, 6)]:
            size = 1 << n
            allbits = size - 1
            q = 1 << j
            X = raw(n, j)
            root = [0] * size
            for c in cols(n, j):
                for s, u in enumerate(sums(c)):
                    root[s] += int(not u)
            assert walsh(X[i] for i in range(size)) == [q * r for r in root]
            assert max(root[1:]) < n and root[0] == q
            f = [int((wt(i) - n // 2) % 3 == 0) for i in range(size)]
            W = walsh(f)
            assert all(3 * abs(W[s]) == (0 if par(s) else 2 * 3 ** (wt(s)//2))
                       for s in range(1, size))
            masks = Counter()
            for v, mult in raw(2*n, j).items():
                m = sum(int((v >> (2*i)) & 3 == 3) << i for i in range(n))
                masks[m] += mult
            none = zeta([masks[i] for i in range(size)])
            direct = 0
            for m, num in masks.items():
                h = wt(m)
                probs = [sum(comb(h, k) for k in range(h+1)
                             if (u+k-n//2) % 3 == 0) for u in range(n+1)]
                direct += num * sum(v * probs[wt(z & ~m)] for z, v in X.items()) * (size >> h)
            signed = sum(W[s]*root[s]*none[allbits ^ s] for s in range(1, size))
            absolute = sum(abs(W[s])*root[s]*none[allbits ^ s] for s in range(1, size))
            assert direct - W[0]*q**4 == signed*q
            assert absolute > abs(signed)
            for c in cols(n, j):
                for mask in [0, 3, 1 << (n-1)]:
                    active = [v for i, v in enumerate(c) if not (mask >> i) & 1]
                    k = [s for s, x in enumerate(sums(active)) if not x and not par(s)]
                    d = len(k).bit_length()-1
                    assert (1 << d) == len(k) and d >= len(active)-j-1
                    assert sum(3**(wt(s)//2) for s in k)**4 >= 2**(4*d) * 3**d
            print("C: n=%d j=%d signed=%s absolute=%s" %
                  (n, j, F(signed, size*q**3), F(absolute, size*q**3)))


    def phase_checks():
        # All directions of a linear fiber, including zero and dependent rows.
        n, j = 7, 3
        q0 = 1 << j
        rows = [(1 << (i+1))-1 for i in range(n)]
        assert rank(rows) == n
        count = 0
        for c in cols(n, j):
            sc = sums(c)
            a = [sc[v] for v in rows]
            masks = [dotrow(a, h) for h in range(q0)]
            for t in [1, 2, 3]:
                p = F(1, 2**t)
                prob = Counter()
                for ms in product(masks, repeat=t):
                    s = (1 << n) - 1
                    for m in ms:
                        s &= m
                    prob[s] += 1
                den = q0**t
                moment = sum(F(v, den * 2**wt(s)) for s, v in prob.items())
                # Stopping at the first dependent selection, with suffix intact.
                actual, ideal = F(0), F(0)
                for s in range(1 << n):
                    selected = [i for i in range(n) if s >> i & 1]
                    dep = rank(a[i] for i in selected) < len(selected)
                    cut = n
                    if dep:
                        if rank(a[i] for i in selected[:-1]) < len(selected)-1:
                            continue
                        cut = selected[-1]+1
                    e = sum(F(v, den*2**wt(z >> cut)) for z,v in prob.items()
                            if z & s == s)
                    u = p**wt(s) * (1-p/2)**(n-cut)
                    if dep:
                        assert max(e, u) <= p**(wt(s)-1)
                    else:
                        assert e == u
                    actual += F(-1,2)**wt(s)*e
                    ideal += F(-1,2)**wt(s)*u
                assert actual == moment and ideal == (1-p/2)**n
                bad = sum(F(v,den) for z,v in prob.items()
                          if rank(a[i] for i in range(n) if z >> i & 1) < wt(z))
                for coeff in [19, 50, 91]:
                    # Sum in Z[omega]. Squared modulus of u+v*omega is u*u-u*v+v*v.
                    w = [0,0,0]
                    for y in range(q0):
                        m = masks[y] ^ coeff
                        w[(n-2*wt(m)) % 3] += (-1)**par(sc[42] & y)
                    u, v = w[0]-w[2], w[1]-w[2]
                    assert F(u*u-u*v+v*v, q0*q0)**(1 << (t-1)) <= moment+bad
                    for z in prob:
                        # A surviving term has coefficient (-2)^t = 1 mod 3.
                        if rank(a[i] for i in range(n) if z >> i & 1) == wt(z):
                            b = Counter((wt(z)-2*wt((m ^ coeff) & z))%3 for m in masks)
                            u, v = b[0]-b[2], b[1]-b[2]
                            assert (u*u-u*v+v*v)*4**wt(z) == q0*q0
                    count += 1
        print("Difference and stopped-product checks:", count)


    def compose(g, h):
        return g[0]*h[0], (g[1]+g[0]*h[1])%3


    def inverse(g):
        return g[0], (-g[0]*g[1])%3


    def s3_checks():
        one = (1,0)
        letters = [(1,1),(1,2),(-1,0),(-1,1),(-1,2)]
        count = 0
        for w in product(letters, repeat=5):
            prefix = 0
            co = Counter()
            for i,(s,u) in enumerate(w):
                end = prefix ^ (1 << i)
                co[prefix] += 2*u
                co[end] -= 2*u
                if s == -1:
                    prefix = end
            active = [v for v in co if v and co[v]%3]
            assert rank(active) == len(active)
            for z in range(32):
                g = one
                flips = []
                for i,h in enumerate(w):
                    flip = inverse(h) if z >> i & 1 else h
                    flips.append(compose(compose(g,flip),inverse(g)))
                    if z >> i & 1:
                        g = compose(g,h)
                assert g == ((-1)**par(prefix & z), sum(u*(-1)**par(v & z)
                                                       for v,u in co.items())%3)
                for i in range(1,5):
                    if w[i][0] == w[i-1][0] == -1:
                        assert (w[i] == w[i-1]) == (flips[i] == flips[i-1])
                if z in [7,20]:
                    for mask in [5,17,23,30]:
                        f = h = one
                        for i,letter in enumerate(w):
                            if mask >> i & 1:
                                f = compose(f,flips[i])
                            if (z ^ mask) >> i & 1:
                                h = compose(h,letter)
                        assert compose(f,g) == h
                count += 1
        print("Affine S3 paths:", count)


    def after(f, g):
        return tuple(g[i] for i in f)


    def constant(f):
        return len(set(f)) == 1


    def gap_checks():
        # Normalized programs with a permutation stretch after each slot.
        ident = (0,1,2)
        perm = list(permutations(ident))
        maps = [z for z in product(range(3),repeat=3) if z not in perm]
        P, M = (0,0,1), (0,2,2)
        count = clean = 0
        for seed in range(75):
            n = 5
            S = [(rng.choice(maps),ident if rng.randrange(3) else rng.choice(maps))
                 for _ in range(n)]
            R = [rng.choice(perm) for _ in range(n)]
            if seed == 0:
                S = [(P,P),(M,ident),(P,P),(M,ident),(P,P)]
                R = [ident]*n
            dangerous = []
            for i in range(n):
                if any(constant(f) for f in S[i]):
                    dangerous.append((i,i))
                ps = {ident}
                for j in range(i+1,n):
                    ps |= {after(u,R[j-1]) for u in ps}
                    if any(constant(after(after(f,u),g)) for u in ps
                           for f in S[i] for g in S[j]
                           if len(set(f)) == len(set(g)) == 2):
                        dangerous.append((i,j))
                    if ident not in S[j]:
                        break
            markers = [(i,j) for i,j in dangerous if not any(
                i <= a <= b <= j and (a,b)!=(i,j) for a,b in dangerous)]
            if seed == 0:
                assert markers == [(0,2),(2,4)]
            assert len(set(i for i,j in markers)) == len(markers)
            assert len(set(j for i,j in markers)) == len(markers)
            def exc(i,j):
                return i < 0 or j == n or any(i <= a <= b <= j for a,b in markers)
            data = defaultdict(list)
            for z in range(1 << (2*n)):
                F0 = [S[i][(z >> i)&1] for i in range(n)]
                T0 = [R[i] if z >> (n+i) & 1 else ident for i in range(n)]
                actual = [-1] + [i for i in range(n) if F0[i] != ident] + [n]
                A = [(i,j) for i,j in zip(actual,actual[1:]) if exc(i,j)]
                reset = set(actual)
                for i in actual[1:-1]:
                    g = F0[i]
                    prev = i
                    for j in range(i+1,n):
                        g = after(after(g,T0[j-1]),F0[j])
                        if j not in reset:
                            continue
                        if (prev,j) in A:
                            break
                        prev = j
                        assert len(set(g)) == 2
                        assert set(g) == set(F0[j])
                        u = F0[i].index(min(F0[i]))
                        bit = int(g[u] != min(F0[j]))
                        data[i,j,F0[i],F0[j]].append((z, bit))
                        clean += 1
                # Test the Mobius identity on an arbitrary extension table.
                k = [j-i-1 for i,j in A]
                vals = [par((s+1)*(z+3)) for s in range(1 << len(A))]
                total = [sum((-1)**(wt(s)-wt(a))*vals[a] for a in subsets(s))
                         for s in range(1 << len(A))]
                assert sum(total) == vals[-1]
                cost = [sum(k[i] for i in range(len(A)) if s >> i & 1)
                        for s in range(1 << len(A))]
                H = 1
                err = abs(sum(v for s,v in enumerate(total) if cost[s] <= H)-vals[-1])
                if cost[-1] <= H:
                    assert err == 0
                elif max(k) <= H:
                    assert err <= 2*sum(3**wt(s) for s,w in enumerate(cost) if H<w<=2*H)
                else:
                    assert err <= 2*sum(2**wt(s) for s,w in enumerate(cost) if w<=H)
                count += 1
            for (i,j,_,_), pairs in data.items():
                mask = sum(1 << h for h in range(i+1,j)) | sum(1 << (h+n) for h in range(i,j))
                v = [1+2*(z & mask) for z,t in pairs]
                assert rank(v) == rank(a | (t << (2*n+1)) for a,(_,t) in zip(v,pairs))
        assert clean > 0
        print("Three-state inputs / clean transports:",count,clean)


    def detpoly(A,r):
        n = len(A)
        d = r+(n-1).bit_length()
        M = [[0]*r for _ in range(r)]
        for i,j in product(range(r),repeat=2):
            for a,b in product(range(n),repeat=2):
                if A[a] >> b & 1:
                    M[i][j] ^= 1 << ((a << i)+(b << (d+j)))
        ans = 0
        for p in permutations(range(r)):
            z = 1
            for i,b in enumerate(p):
                z = mul(z,M[i][b])
            ans ^= z
        return ans


    def quadratic_checks():
        cnt = compressed = 0
        for A in product(range(8),repeat=3):
            for r in range(1,rank(A)+1):
                D = detpoly(A,r)
                assert D and D.bit_length() <= (1 << (2*(r+2)+1))
                cnt += 1
        for A,r in [((2,1,0),2), ((1,2,4),3), ((5,7,1),2), ((3,3,0),1)]:
            j = 11
            D = detpoly(A,r)
            f = modpoly(j)
            bad = roots = 0
            for c in cols(3,j):
                T = sums(c)
                # V A V^t: for each bit of a field element, sum the corresponding rows of A.
                rr = rank(T[sums(A)[dotrow(c,1 << i)]] for i in range(j))
                e = D
                v = 0
                while e:
                    k = e.bit_length()-1
                    v = rem(mul(v,c[1]),f) ^ (D >> k & 1)
                    e >>= 1
                assert not v or rr >= r
                roots += int(not v)
                bad += int(rr < r)
                compressed += 1
            assert bad <= roots <= D.bit_length()-1
        for _ in range(96):
            n = 6
            Q = [(1 << i,1 << j) for i,j in combinations(range(n),2) if rng.randrange(2)]
            linear = rng.randrange(1 << n)
            def sign(z):
                return (-1)**(par(linear & z)+sum(bool(z&a and z&b) for a,b in Q))
            for c in cols(n,4):
                T = [dotrow(c,y) for y in range(16)]
                polar = [sum((sign(T[1 << i]^T[1 << k])*sign(T[1 << i])*sign(T[1 << k])<0)<<k
                             for k in range(4)) for i in range(4)]
                w = walsh(sign(z) for z in T)
                assert all((v*v << rank(polar)) in (0,256) for v in w)
                assert sum(v != 0 for v in w) == 1 << rank(polar)
        print("Moore determinants / compressed ranks / polar spectra:",cnt,compressed,96*16)


    def prod(xs):
        t = 1
        for a in xs:
            t *= a
        return t


    def step_checks():
        # A single ideal step, stopping sets grouped by last index. Sum integer
        # numerators squared and verify that all within-group cross terms cancel.
        clauses = (1,6,56)
        H, n, r = 2, 6, F(3,4)
        z = -1
        nu = [1+(z-1)*((1+2*r)/4)**wt(C) for C in clauses]
        scale = 2**12
        avg = [0]*3
        var = [0]*3
        squared = [0]*3
        diagonal = [0]*3
        for live, x in product(range(1 << n), repeat=2):
            fs = [1+(z-1)*int(not (x & C & ~live))*r**wt(live & C) for C in clauses]
            for i,f in enumerate(fs):
                avg[i] += f
                var[i] += (f-nu[i])**2
            pending = [(0,F(1))]
            stopped = []
            for i,C in enumerate(clauses):
                new = []
                terms = []
                for w,v in pending:
                    new.append((w,v*nu[i]))
                    h = v*(fs[i]-nu[i])
                    if w+wt(C)>H:
                        terms.append(h)
                    else:
                        new.append((w+wt(C),h))
                pending = new
                b = sum(terms)
                stopped.append(b*prod(fs[i+1:]))
                squared[i] += b*b
                diagonal[i] += sum(u*u for u in terms)
            assert sum(stopped)+sum(v for w,v in pending) == prod(fs)
        assert squared == diagonal and sum(squared)>0
        for i,C in enumerate(clauses):
            assert avg[i] == scale*nu[i]
            assert var[i] <= scale*4*F(17,20)**wt(C)*F(5,8)**wt(C)
        # Exact ideal transition on the entire polynomial in the mark variable.
        for w in range(1,9):
            for k in range(6):
                r1 = F(1,2)+F(1,4*(2**k))
                r0 = (1+2*r1)/4
                assert sum(comb(w,a)*F(1,2)**a*F(1,4)**(w-a)*r1**a
                           for a in range(w+1)) == r0**w
                assert (1+2*r1*r1)/4 <= F(17,20)*r0
        print("Ideal steps / mark transitions:",scale,48)


    def stage_checks():
        # Tiny version of (12), complete enumeration by convolution of integer laws.
        n, j = 8, 3
        N = 1 << n
        full = N-1
        law = raw(n,j)
        mass = 1 << (2*j)
        clauses = [3,12,48,192]
        R = 2
        cache = {}

        def project(mask):
            if mask not in cache:
                dist = Counter()
                for x,v in law.items():
                    dist[mask & x] += v
                cache[mask] = dist
            return cache[mask]

        # The per-fiber unsigned Walsh sum for a single group in OBSTRUCTION §1.
        W = walsh(int(all(x & c for c in clauses)) for x in range(N))
        for c in cols(n,j):
            dep = sums(c)
            for active in range(N):
                mass_abs = sum(abs(W[s]) for s in subsets(active) if not dep[s])
                inv = [prod(2 + (1 << wt(b & active))*int(not (x & b & active))
                            for b in clauses) for x in [dotrow(c,y) for y in range(1<<j)]]
                assert mass_abs*(1 << j) == sum(inv)
                assert sum(inv) >= inv[0] >= prod(6 if b & active == b else 3 for b in clauses)

        # Dead assignments are kept at their actual coordinates.
        hist = Counter({(full,0):1})
        for i in range(R):
            nxt = Counter()
            for (live,x),m in hist.items():
                for new,t in project(live).items():
                    for word,u in project(live ^ new).items():
                        nxt[new,word|x] += m*t*u
            hist = nxt
            assert sum(hist.values()) == mass**(2*i+2)
            assert all(not (live & x) for live,x in hist)

        output = Counter()
        for (live,x),m in hist.items():
            for word,t in project(live).items():
                output[word|x] += m*t
        total = mass**(2*R+1)
        assert sum(output.values()) == total

        # Independent bitwise check of the same output law by Walsh means.
        base = walsh(law[x] for x in range(N))
        freq = base
        for _ in range(R):
            freq = [sum(v*freq[s & mask]*base[s & ~mask] for mask,v in law.items())
                    for s in range(N)]
        assert freq == walsh(output[x] for x in range(N))
        shifted = Counter()
        for x,m in output.items():
            for u,k in law.items():
                shifted[x ^ u] += m*k
        assert sum(shifted.values()) == total*mass
        assert walsh(shifted[i] for i in range(N)) == [
            u*v for u,v in zip(freq,walsh(law[x] for x in range(N)))]
        for dist,t in [(output,total),(shifted,total*mass)]:
            for lits in [0,53,211]:
                groups = [int(all((x^lits)&c for c in clauses[:2]))
                          +int(all((x^lits)&c for c in clauses[2:])) for x in range(N)]
                mu = F(sum(groups),N)
                for s in (1,2,3):
                    e = sum(F(dist[x],t)*(g-mu)**(2*s) for x,g in enumerate(groups))
                    u = sum((g-mu)**(2*s) for g in groups)/N
                    assert e >= mu**(2*s)*F(sum(dist[x] for x,g in enumerate(groups) if g==0),t)
                    err = max(abs(sum((F(dist[x],t)-F(1,N))*
                                      int(all((x^lits)&c for c in cs)) for x in range(N)))
                              for cs in (clauses[:2],clauses[2:],clauses))
                    assert abs(e-u) <= (2+mu)**(2*s)*err
        print("Scaled CNF / D iteration: %d seeds, %d histories, %d outputs" %
              (total,len(hist),len(output)))


    def limits():
        # Consecutive 2j-bit agreement implies identical tails, even across field seeds.
        windows = 0
        for j in [2,3,4,5,6]:
            law = raw(6*j,j)
            for pos in range(3*j+1):
                observed = {}
                for x in law:
                    w = (x >> pos) & ((1 << (2*j))-1)
                    z = x >> (pos+2*j)
                    assert observed.setdefault(w,z) == z
                    windows += 1
        # On a raw mask, verify the conditional discrepancy using integer histories.
        n,j = 10,3
        law = raw(n,j)
        tail = 0b1111000000
        observed = defaultdict(Counter)
        other = Counter()
        for z, mult in raw(2*n,5).items():
            m = sum(int((z >> (2*i)) & 3 == 3) << i for i in range(n))
            other[m] += mult
        for m,v in other.items():
            for x,u in law.items():
                observed[m,x & ~m][par(x & tail)] += v*u
        forced = sum(sum(row.values()) for (m,x),row in observed.items()
                     if m & tail and not (m & 63))
        delta = sum(abs(row[0]-row[1]) for (m,x),row in observed.items() if m & tail)
        assert 0 < forced <= delta <= sum(law.values())*sum(other.values())
        # A parity on Frobenius powers, built by factoring the specified divisor.
        cases = 0
        for C,r in [(1,3),(2,3),(3,3),(4,3),(1,5),(2,5),(5,5)]:
            h = (1 << r)-1
            a = C+1
            t = next(u for u in range(1,a+1) if (u*h+1)%a == 0)
            j = t*h
            L = (j+1)//a
            if L<2:
                continue
            G = (1 << h)|1
            g = 1
            f = G
            for d in range(1,r+1):
                for p in range((1 << d)+1,1 << (d+1),2):
                    if not rem(f,p):
                        f = divmod2(f,p)[0]
                        if g.bit_length()-1+d <= L-2:
                            g = mul(g,p)
            d = g.bit_length()-1
            assert f==1 and L-2-r<d<=L-2 and not rem((1 << j)|1,g)
            if j<=14:
                m = modpoly(j)
                roots = 0
                for x in range(1 << j):
                    y, v = x, 0
                    for i in range(d+1):
                        if g >> i & 1:
                            v ^= y
                        y = rem(mul(y,y),m)
                    roots += int(v == 0)
                assert roots == (1 << d)
            cases += 1
        print("Agreement windows / parity constructions:",windows,cases)


    def marker_checks():
        # Slots indexed in the original order with zero, one or several
        # permutation controls per intervening stretch. A tag 1 means skipped,
        # 0 means fixed reset, -1 means still available. Original slots optional.
        ident = (0,1,2)
        perms = list(permutations(ident))
        resets = [f for f in product(range(3),repeat=3) if len(set(f)) == 2]
        def units(word):
            count = 0
            last = None
            for p in word:
                if p == ident:
                    continue
                if p != last or after(p,p) != ident:
                    count += 1
                last = p
            return count
        def markers(tags, r, paths):
            danger = []
            keep = [i for i,v in enumerate(tags) if v != 1]
            for i,j in combinations(keep,2):
                if 0 in tags[i+1:j]:
                    continue
                if any(constant(after(after(r[i],g),r[j])) for g in paths[i,j]):
                    danger.append((i,j))
            return [(i,j) for i,j in danger if not any(i<=a and b<=j and (a,b)!=(i,j)
                                                         for a,b in danger)]
        tests = rods = maximum = 0
        for _ in range(180):
            n = 10
            r = [rng.choice(resets) for _ in range(n)]
            stretches = [[rng.choice(perms) for _ in range(rng.randrange(5))]
                         for i in range(n-1)]
            paths = {}
            for i in range(n-1):
                ps = {ident}
                for j in range(i+1,n):
                    for g in stretches[j-1]:
                        ps |= {after(h,g) for h in ps}
                    paths[i,j] = set(ps)
            orig = markers([-1]*n,r,paths)
            for k in range(n):
                maximum = max(maximum,sum(i<=k<j for i,j in orig))
                assert sum(i<=k<=j for i,j in orig) <= 4
            for _ in range(20):
                tags = [rng.choice([-1,0,1,1]) for _ in range(n)]
                keep = [i for i,v in enumerate(tags) if v!=1]
                res = markers(tags,r,paths)
                for i,j in res:
                    assert any(i<=u<v<=j and 0 not in tags[u+1:v] for u,v in orig)
                for rate in [F(1,2),F(3,4)]:
                    W = sum(rate**tags[u+1:v].count(-1) for u,v in orig if 0 not in tags[u+1:v])
                    assert sum(rate**tags[u+1:v].count(-1) for u,v in res) <= 2*W/(1-rate)**2
                for i,j in zip(keep,keep[1:]):
                    merged = units([p for w in stretches[i:j] for p in w])
                    m = sum(i<=u<v<=j for u,v in orig)
                    if not m:
                        assert merged <= 3
                    if merged>3:
                        assert (i,j) in res
                    extra = sum(units(w) for w in stretches[i:j] if units(w)>3)
                    assert merged <= extra+3*(6*m+3)
                    rods += 1
                tests += 1
        assert maximum<=3
        print("Residual programs / joined stretches / max cut overlap:",tests,rods,maximum)


    def crossing_checks():
        # Each Fourier row is tracked as integers with denominator 2^i.
        maps = list(product(range(3),repeat=3))
        ident = (0,1,2)
        n = 7
        paths = stops = 0
        for _ in range(48):
            prog = [(rng.choice(maps),rng.choice(maps)) for i in range(n)]
            current = {0:Counter({ident:1})}
            cut = []
            for i, (p,q) in enumerate(prog):
                fresh = {}
                for s,row in current.items():
                    for bit in range(2):
                        u = Counter()
                        for f,v in row.items():
                            u[after(f,p)] += v
                            u[after(f,q)] += (-1)**bit*v
                        key = s | (bit<<i)
                        length = sum(v*v for v in u.values())
                        if length*64 < 4**(i+1):
                            assert key
                            cut.append((i+1,key,u))
                            stops += int(length>0)
                        else:
                            fresh[key] = u
                current = fresh
            terms = cut + [(n,s,row) for s,row in current.items()]
            for z in range(1<<n):
                f = ident
                for i,pair in enumerate(prog):
                    f = after(f,pair[z>>i & 1])
                recon = Counter()
                for l,s,row in terms:
                    mult = (-1)**par(z&s)*(1 << (n-l))
                    for b,v in row.items():
                        if v:
                            for i in range(l,n):
                                b = after(b,prog[i][z>>i & 1])
                            recon[b] += mult*v
                assert recon[f] == 1<<n and all(not v or b==f for b,v in recon.items())
                paths += 1
        assert stops
        print("First-crossing path reconstructions / nonzero stops:",paths,stops)



    def main():
        root_checks()
        phase_checks()
        s3_checks()
        gap_checks()
        marker_checks()
        crossing_checks()
        quadratic_checks()
        step_checks()
        stage_checks()
        limits()
        print("PASS: deterministic finite checks only")



    main()


def signed_rules():
    """Finite checks for the paper. Standard library, integer and rational arithmetic only."""
    from collections import Counter, defaultdict
    from fractions import Fraction as F
    from itertools import combinations, product
    from math import comb
    from random import Random

    if not __debug__:
        raise RuntimeError("Run without -O so the mathematical checks are active.")


    def pop(x):
        return bin(x).count("1")


    def parity(x, a):
        return (-1) ** pop(x & a)


    def weight(z):
        return sum(t != 0 for t in z)


    def dot(x, y):
        return sum(i * j for i, j in zip(x, y)) % 3


    def span(xs):
        v = {0}
        for x in xs:
            v |= {y ^ x for y in v}
        return v


    def six_bit_tables():
        classes = [[x for x in range(64) if pop(x) % 3 == r] for r in range(3)]
        assert list(map(len, classes)) == [22, 21, 21]
        rows = []
        for r, pool in enumerate(classes):
            if r == 0:
                row = [0]
                for x in pool:
                    if pop(x) == 3 and x not in span(row):
                        row.append(x)
            else:
                row = [x for x in pool if pop(x) == r]
                row.append(next(x for x in pool if pop(x) == r + 3))
            assert len(row) <= 16
            row.extend([x for x in pool if x not in row][:16 - len(row)])
            assert len(span([row[0] ^ x for x in row])) == 64
            rows.append(sorted(row))
        rows.append(sorted(set(range(64)) - set(sum(rows, []))))
        assert all(len(row) == 16 for row in rows)
        assert sorted(sum(rows, [])) == list(range(64))
        for a in range(1, 64):
            sums = [sum(parity(x, a) for x in row) for row in rows]
            assert sum(sums) == 0 and max(map(abs, sums[:3])) <= 14
        # Every output parity of each four-bit table has its stated polynomial form.
        for row in rows:
            for a in range(64):
                f = [pop(x & a) % 2 for x in row]
                co = f[:]
                for i in range(4):
                    for x in range(16):
                        if (x >> i) & 1:
                            co[x] ^= co[x ^ (1 << i)]
                assert all(sum(co[s] for s in range(16) if s & x == s) % 2 == f[x]
                           for x in range(16))
        print("PASS six-bit tables: 3 affine spans, 63 parities, 256 polynomial tables")


    def code_tests():
        # Both uniform Toeplitz projections, including the non-square case.
        m, k = 2, 4
        diags = list(product(range(3), repeat=m+k-1))
        matrices = [tuple(tuple(d[j-i+m-1] for j in range(k)) for i in range(m))
                    for d in diags]
        checks = 0
        for left in (False, True):
            p, q = (m, k) if left else (k, m)
            for a in product(range(3), repeat=p):
                if any(a):
                    c = Counter(tuple(dot(a, v) for v in (zip(*H) if left else H))
                                for H in matrices)
                    assert len(c) == 3**q and len(set(c.values())) == 1
                    checks += 1
        assert 3**2 * 8**32 * 4 < 9**32  # first bound (4), square and raise to 32
        assert (6 * 1024) < 2**13 and 3**2 > 2**3
        assert 8195 * 120 < 2**20 and 96 * 2**20 <= 2**27
        # A two-row toy matrix with dual distance six. Count all projections
        # for each prescribed erased pair and each disjoint triple.
        H = ((1, 1, 1, 0, 0, 0, 1, 1, 1), (0, 0, 0, 1, 1, 1, 1, 1, 1))
        dual = [tuple(dot(a, v) for v in zip(*H)) for a in product(range(3), repeat=2)]
        assert min(weight(z) for z in dual if any(z)) == 6
        ker = [v for v in product(range(3), repeat=9) if all(dot(row, v) == 0 for row in H)]
        assert len(ker) == 3**7
        projection_count = 0
        for coords in combinations(range(9), 5):
            freq = Counter(tuple(v[i] for i in coords) for v in ker)
            assert len(freq) == 3**5 and set(freq.values()) == {9}
            projection_count += comb(5, 2) * 9
        # Exact character independence of all combinations of the homogenous vectors
        # on a smaller affine slice, with two prescribed trits.
        H0 = ((1, 1, 1, 1),)
        for u, v in product(range(3), repeat=2):
            sol = [x for x in product(range(3), repeat=4)
                   if x[:2] == (u, v) and dot(x, H0[0]) == 0]
            homogeneous = [(0, 0, j, -j % 3) for j in range(3)]
            cnt = Counter(tuple((sol[0][i] + sum(a * z[i] for a, z in zip(c, homogeneous))) % 3
                                for i in range(4))
                          for c in product(range(3), repeat=len(homogeneous)))
            assert set(cnt) == set(sol) and set(cnt.values()) == {9}
        print("PASS code: %d Toeplitz uniformity tests, %d erased-pair projections"
              % (checks, projection_count))


    def interpolation(r, a, dmax):
        nodes = [F(0)] if not r else [a * i / r for i in range(r+1)]
        co = []
        for i, z in enumerate(nodes):
            t = F(1)
            for j, y in enumerate(nodes):
                if i != j:
                    t *= (1-y)/(z-y)
            co.append(t)
        A = sum(map(abs, co))
        assert A <= (6/a)**r
        b = [sum(t * z**d for t, z in zip(co, nodes)) for d in range(dmax+1)]
        assert b[:r+1] == [1] * (r+1)
        assert all(0 <= x <= min(1, A * a**d) for d, x in enumerate(b))
        return nodes, co, b


    def witness_tests():
        count = 0
        for r in range(13):
            for a in (F(1, 2), F(1, 13), F(1, 64)):
                interpolation(r, a, 48)
                count += 49
        # Also exercise the very small actual node scale.
        for r in range(4):
            interpolation(r, F(1, 2**8192), 6)
            count += 7
        # Toy K = repetition code on seven trits. The dual consists of words
        # of trit sum zero. Work with a representative whose last trit is zero.
        k = 7
        dual = [v for v in product(range(3), repeat=k) if sum(v) % 3 == 0]
        assert len(dual) == 3**(k-1) and min(weight(v) for v in dual if any(v)) == 2
        multiplicities = Counter(map(weight, dual))
        rows = [x + (0,) for x in product(range(3), repeat=k-1)]
        # Cyclotomic arithmetic in the basis 1,omega. Group the inverse
        # transform by frequency weight once, with no complex rounding.
        hist = {}
        for x in rows:
            out = [[0, 0, 0] for _ in range(k+1)]
            for f in dual:
                out[weight(f)][dot(x, f)] += 1
            assert all(u == v for _, u, v in out)
            hist[x] = [u - w for u, _, w in out]
        cases = 0
        for r in range(4):
            a = F(1, 64)
            nodes, co, b = interpolation(r, a, k)
            coeff = [3 * sum(t * ((1+2*z)/3)**(k-d) * ((1-z)/3)**d
                             for z, t in zip(nodes, co)) for d in range(k+1)]
            norm = sum(multiplicities[d] * abs(coeff[d]) for d in multiplicities)
            assert norm <= (1 + 2*a**k) * sum(map(abs, co))
            fair = F(0)
            for x in rows:
                ds = [k - x.count(j) for j in range(3)]
                val = sum(b[d] for d in ds)
                assert val == sum(t * c for t, c in zip(hist[x], coeff))
                assert 0 <= val <= 1 + 2*max(b[4:])
                if min(ds) <= r:
                    assert val >= 1
                # Exact binary uniform mean using weights 22,21,21 in each bundle.
                fair += val * sum(22**(k-d) * 21**d for d in ds) / 64**k
                cases += 1
            # At a nonzero character the mean on a six-bit bundle is 1/64.
            assert fair == sum(multiplicities[d] * coeff[d] / 64**d for d in multiplicities)
            if r <= 2:
                assert fair < F(1, 4)
        # Negative masses, unequal error placement, then the amplification of §4.2.
        # For r=0, exact K-membership is the local witness in the toy model.
        local_fair = F(22**7 + 2*21**7, 64**7)
        B, W, j = 16, 3, 4
        masses = [(0, F(1, 2)), (1, F(3, 2)), (2, F(-1))]
        assert sum(p for _, p in masses) == 1 and sum(abs(p) for _, p in masses) == W
        def q(hits):
            return 1 - F(B-hits, B)**j
        signed = sum(p*q(B-errors) for errors, p in masses)
        uniform = sum(comb(B, hits) * local_fair**hits * (1-local_fair)**(B-hits)
                      * q(hits) for hits in range(B+1))
        assert abs(signed-1) <= W*F(1, 8)**j and uniform <= j*local_fair
        assert signed - uniform > F(1, 2)
        print("PASS interpolation: %d moments, %d coset transforms, signed amplification"
              % (count, cases))


    # a+b*omega arithmetic, omega^2 = -1-omega.
    def cmul(x, y):
        a, b = x
        c, d = y
        return (a*c-b*d, a*d+b*c-b*d)


    def norm2(z):
        a, b = z
        return a*a+b*b-a*b


    def phase_tests():
        roots = [(1, 0), (0, 1), (-1, -1)]
        count = 0
        for k in range(1, 6):
            for base in product(range(2), repeat=k):
                for coeff in product((1, 2), repeat=k):
                    v = (1, 0)
                    for a, b in zip(coeff, base):
                        w = [roots[a * (b ^ (z != 0)) % 3] for z in range(3)]
                        assert all((b ^ (z != 0)) == (b + (1-2*b)*z*z) % 3
                                   for z in range(3))
                        v = cmul(v, tuple(sum(t) for t in zip(*w)))
                    assert norm2(v) == 3**k
                    count += 1
        for d in (1, 2, 3):
            q = F(1, 2**d)
            for k in range(1, 11):
                ev = sum(q**pop(mask) * (1-q)**(k-pop(mask)) * F(1, 2**pop(mask))
                         for mask in range(1 << k))
                assert ev == (1-q/2)**k
        print("PASS ternary filler: %d active phases, 30 exact mask expectations" % count)


    def counts(u, b, a):
        h = u * 2**b
        raw = [comb(h, j)*(2**b-1)**(h-j) for j in range(h+1)]
        corrected = raw[:]
        for r in range(u//2):
            corrected[r] = 0
            d = u-r
            for j in range(a+1):
                c = (-1)**j * comb(d+j-1, j) * comb(d+a, a-j)
                t = F(1)
                for i in range(a+1):
                    if i != j:
                        t *= F(r-u-i, j-i)
                assert c == t
                corrected[u+j] += raw[r]*c
        for power in range(a+1):
            assert sum((x-y)*i**power for i, (x, y) in enumerate(zip(raw, corrected))) == 0
        return raw, corrected


    def protection_tests():
        for u, b, a in ((8, 2, 1), (16, 3, 1), (32, 2, 2), (64, 2, 3), (128, 2, 4)):
            raw, new = counts(u, b, a)
            h = len(raw)-1
            assert sum(new) == 2**(b*h) and not any(new[:u//2])
            assert all(0 <= y <= 2*x for x, y in zip(raw, new))
            for i in range(1, a+1):
                assert sum(y*comb(j, i) for j, y in enumerate(new))*2**(b*i) == sum(raw)*comb(h, i)
            excess = [max(0, y-x) for x, y in zip(raw, new)]
            missing = [max(0, x-y) for x, y in zip(raw, new)]
            assert sum(excess) == sum(missing) > 0
            # Exact law after retaining common mass and routing the rest.
            for j in range(h+1):
                assert min(raw[j], new[j]) + F(sum(missing)*excess[j], sum(excess)) == new[j]
        # A deliberately invalid small instance must not silently pass.
        assert min(counts(16, 2, 2)[1]) < 0
        print("PASS protected clauses: 5 scaled laws and couplings, 1 negative control")


    def step4(state, bit, clause_end, group_end):
        # 0 previous success, 1 group failed, 2 waiting, 3 satisfied.
        if state == 0:
            return 0
        if state == 1:
            return 2 if group_end else 1
        success = bit or state == 3
        if group_end:
            return 0 if success else 2
        if clause_end:
            return 2 if success else 1
        return 3 if success else 2


    def accept4(bits, b, s):
        state = 2
        for i, bit in enumerate(bits, 1):
            state = step4(state, bit, i % b == 0, i % s == 0)
        return state == 0


    def layout_tests():
        programs = 0
        for b, s, groups in ((2, 4, 3), (3, 6, 2), (2, 8, 2)):
            count = 0
            for word in product(range(2), repeat=s*groups):
                target = any(all(any(word[i:i+b]) for i in range(j, j+s, b))
                             for j in range(0, len(word), s))
                assert accept4(word, b, s) == target
                count += int(target)
                programs += 1
            assert count == (1 << (s*groups)) - (2**s-(2**b-1)**(s//b))**groups
        # Group Z_2^2. Confirm the 16 labels and exact projected-walk bounds.
        def labels(x):
            a, b = divmod(x, 2)
            return [x]*8 + [x ^ 1, x ^ 2]*2 + [2*(a ^ b)+b, 2*a+(b ^ a)]*2
        M = [[labels(i).count(j) for j in range(4)] for i in range(4)]
        assert all(sum(r) == 16 for r in M)
        assert M == [list(row) for row in zip(*M)]
        assert all(sorted(labels(i)[p] for i in range(4)) == list(range(4)) for p in range(16))
        def times(A, B):
            return [[sum(a*b for a, b in zip(r, c)) for c in zip(*B)] for r in A]
        # Squared walk has strictly positive entries. The minimum entry supplies
        # a uniform component, a certified bound on the leftover operator norm.
        T = times(M, M)
        eta = 1-F(4*min(map(min, T)), 256)
        assert 0 < eta < 1
        tested = 0
        for sets in product(range(16), repeat=3):
            v = [1]*4
            bound = F(1)
            for j, subset in enumerate(sets):
                if j:
                    v = times([v], T)[0]
                v = [n if subset & (1 << i) else 0 for i, n in enumerate(v)]
                bound *= F(pop(subset), 4) + eta
            assert F(sum(v), 4*256**2) <= bound
            tested += 1
        # Scaled masks place a point in each of several columns. Search a layout,
        # then enumerate every replacement (even when the other bits all equal 1).
        masks = [((0, 0), (1, 0), (2, 0)), ((0, 1), (2, 2), (3, 2)),
                 ((1, 2), (3, 0), (4, 1)), ((4, 0), (5, 0), (0, 0))]
        def layout_ok(v):
            return all(len(set(r ^ v[i] for i, r in mask)) == len(mask) for mask in masks)
        shifts = next(v for v in product(range(4), repeat=6) if layout_ok(v))
        assert shifts != (0,)*6
        assert all(T[i][j] for i, j in zip(shifts, shifts[1:]))
        repairs = 0
        for zeros in combinations(range(6), 2):
            for mask in masks:
                for changes in product(range(2), repeat=len(mask)):
                    x = {(i, g ^ shifts[i]): int(i not in zeros)
                         for g in range(4) for i in range(6)}
                    x.update(zip(mask, changes))
                    ordered = [x[i, g ^ shifts[i]] for g in range(4) for i in range(6)]
                    assert not accept4(ordered, 1, 6)
                    repairs += 1
        print("PASS width four: %d inputs, %d walk bounds, %d listed-mask repairs"
              % (programs, tested, repairs))


    def xor_measure(a, b):
        out = defaultdict(F)
        for x, p in a.items():
            for y, q in b.items():
                out[x ^ y] += p*q
        return dict(out)


    def tv(a, b):
        return sum(abs(a.get(x, 0)-b.get(x, 0)) for x in set(a) | set(b))/2


    def grid(law, b):
        assert sum(law.values()) == 1 and min(law.values()) >= 0
        m = 1 << b
        lo = F(0)
        out = {}
        for x, p in law.items():
            hi = lo + p
            out[x] = F(sum(lo <= F(i, m) < hi for i in range(m)), m)
            assert abs(out[x] - p) <= F(1, m)
            lo = hi
        assert sum(out.values()) == 1 and tv(law, out) <= F(len(law), 2*m)
        return out


    def test_value(measure, event):
        return sum(p for x, p in measure.items() if (event >> x) & 1)


    def conversion_tests():
        # Disjoint supports for the one-bit sharpness check in §7.3.
        ex = {0: F(3, 5), 1: F(2, 5)}
        v = {0: F(1)}
        for t in range(1, 15):
            v = xor_measure(v, ex)
            assert v[0]-F(1, 2) == F(1, 2*5**t)
        rng = Random(11309)
        U = {x: F(1, 8) for x in range(8)}
        tests = 0
        for trial in range(12):
            # A mass-one signed seed table on 16 seeds with deliberately
            # cancelling collisions. Merge before extracting the positive part.
            raw = [(rng.randrange(8), rng.randrange(-2, 4)) for _ in range(13)]
            raw += [(0, 5), (0, -5)]
            raw.append((1, 16-sum(y for _, y in raw)))
            counts_by_x = defaultdict(int)
            for x, a in raw:
                counts_by_x[x] += a
            mu = {x: F(z, 16) for x, z in counts_by_x.items()}
            W = sum(map(abs, mu.values()))
            assert sum(mu.values()) == 1 and W >= 1
            assert W < sum(abs(y) for _, y in raw)/F(16)
            pos = {x: 2*p/(1+W) for x, p in mu.items() if p > 0}
            theta = (W-1)/(W+1)
            if W > 1:
                neg = {x: -2*p/(W-1) for x, p in mu.items() if p < 0}
                assert sum(neg.values()) == 1
                for x in range(8):
                    assert pos.get(x, 0) == (1-theta)*mu.get(x, 0) + theta*neg.get(x, 0)
            rounded = grid(pos, 8)
            laws = []
            a = b = {0: F(1)}
            for t in range(1, 5):
                a = xor_measure(a, pos)
                b = xor_measure(b, rounded)
                assert tv(a, b) <= t*tv(pos, rounded)
                laws.append((a, b))
            for event in range(256):
                ref = test_value(U, event)
                eps = max(abs(sum(p for x, p in mu.items() if (event >> (x ^ y)) & 1) - ref)
                          for y in range(8))
                assert sum(a for x, a in raw if (event >> x) & 1) == 16*test_value(mu, event)
                for t, (a, b) in enumerate(laws, 1):
                    bound = (1-theta**t)*eps + theta**t
                    assert abs(test_value(a, event)-ref) <= bound
                    assert abs(test_value(b, event)-ref) <= bound + F(t, 32)
                    tests += 1
        print("PASS conversion: %d translated event checks, 14 sharpness identities" % tests)


    def rounding_tests():
        rng = Random(1701)
        total = 0
        for w in (2, 3, 4, 5):
            for n in (3, 7, 11):
                for trial in range(10):
                    perm = list(range(n))
                    rng.shuffle(perm)
                    maps = [tuple(rng.randrange(w) for _ in range(2*w)) for _ in range(n)]
                    start = rng.randrange(w)
                    counts = [0]*w
                    for x in range(1 << n):
                        state = start
                        for idx, f in zip(perm, maps):
                            state = f[2*state+((x >> idx) & 1)]
                        counts[state] += 1
                    for b in (2, 5, 8, 11):
                        row = [0]*w
                        row[start] = 1 << b
                        for f in maps:
                            pre = [0]*w
                            for i, k in enumerate(row):
                                pre[f[2*i]] += k
                                pre[f[2*i+1]] += k
                            row = [t//2 for t in pre]
                        gap = [F(k, 1 << n)-F(a, 1 << b) for k, a in zip(counts, row)]
                        assert min(gap) >= 0 and sum(gap) <= F(n*w, 1 << b)
                        total += 1
        print("PASS estimation: %d rounded rows compared with full enumeration" % total)


    def field_projection_tests():
        # Binary polynomials modulo t^3 + t + 1. A key is a Frobenius orbit.
        def mul(a, b):
            c = 0
            while b:
                if b & 1:
                    c ^= a
                a <<= 1
                if a & 8:
                    a ^= 11
                b >>= 1
            return c

        def value(x, a):
            y = 0
            for j in range(x.bit_length()-1, -1, -1):
                y = mul(y, a) ^ ((x >> j) & 1)
            return y

        def key(a):
            b = mul(a, a)
            c = mul(b, b)
            assert mul(c, c) == a
            return min(a, b, c)

        n = 1 << 10
        E = [[value(i, a) for i in range(n)] for a in range(8)]
        keys = sorted(set(map(key, range(8))))
        assert len(keys) == 4 and sum(len(set(E[a])).bit_length()-1 for a in keys) == 8
        for a in range(8):
            assert len(set(zip(E[key(a)], E[a]))) == len(set(E[key(a)]))
        joint = Counter(zip(*(E[a] for a in keys)))
        assert len(joint) == 256 and set(joint.values()) == {4}
        # All quadratic polynomials in three bits. Test the support estimate
        # on both the full field and the degree-one residue fields.
        monomials = [u for u in range(8) if pop(u) <= 2]
        tables = []
        for p in range(1 << len(monomials)):
            f = [sum((p >> j) & 1 for j, u in enumerate(monomials) if u & x == u) % 2
                 for x in range(8)]
            tab = sum(bit << i for i, bit in enumerate(f))
            for a in range(8):
                hits = sum(f[z] for z in E[a])
                assert hits == 0 or hits >= n//4
            tables.append(tab)
        # For fixed h=2, each truncated sign is a sum of functions of at
        # most three evaluation points. Their common span is spanned by
        # Walsh rows on the label index, since the evaluations are binary linear.
        linear = {a: [sum(((E[a][1 << j] >> bit) & 1) << j for j in range(10))
                      for bit in range(3)] for a in keys}
        freqs = set()
        for tri in combinations(keys, 3):
            freqs |= span(sum((linear[a] for a in tri), []))
        assert len(freqs) == 207

        def transform(v):
            v = v[:]
            k = 1
            while k < len(v):
                for i in range(0, len(v), 2*k):
                    for j in range(i, i+k):
                        v[j], v[j+k] = v[j]+v[j+k], v[j]-v[j+k]
                k *= 2
            return v

        def render(steps):
            live = [True]*n
            out = [1]*n
            for a, mask, b, table in steps:
                for i in range(n):
                    if live[i] and (mask >> E[a][i]) & 1:
                        live[i] = False
                        out[i] = 1-2*((table >> E[b][i]) & 1)
            return out, sum(live)

        rng = Random(11304)
        for _ in range(128):
            steps = [(2, 0, 1, 0), (2, 170, 0, 23), (4, 204, 1, 51)]
            steps += [(rng.randrange(8), rng.choice(tables), rng.randrange(8),
                       rng.randrange(256)) for _ in range(9)]
            assert key(2) == key(4)
            seen = set()
            for end, (a, mask, _, _) in enumerate(steps, 1):
                if any((mask >> z) & 1 for z in set(E[a])):
                    seen.add(key(a))
                if len(seen) == 2:
                    break
            cut, surviving = render(steps[:end])
            full, _ = render(steps)
            if len(seen) == 2:
                assert 16*surviving <= 9*n
            else:
                assert cut == full
            assert sum(x != y for x, y in zip(cut, full)) <= surviving
            assert all(a == 0 or i in freqs for i, a in enumerate(transform(cut)))

        # The projector is the sum of orthogonal Walsh projectors. On a
        # mass-one signed combination, test both the energy and the pair witness.
        coeff = [5, 3, -2, -2]   # common denominator 4, W = 3
        words = []
        signed_energy = 0
        for c in coeff:
            raw = [1-2*rng.randrange(2) for _ in range(8)]
            y = [raw[z] for z in E[2]]
            for i in rng.sample(range(n), 15):
                y[i] *= -1
            words.append(y)
            hat = transform(y)
            energy = sum(hat[i]**2 for i in freqs)
            assert 12*(n*n - energy) <= n*n
            signed_energy += c*energy
        assert signed_energy >= 3*n*n
        assert len(freqs)*4 <= n
        # All distinct sign patterns occur at known coordinates. Compress
        # pairs by their 4-sign columns and account for the diagonal separately.
        cols = Counter(zip(*words))
        best = max(abs(sum(a*u*v for a, u, v in zip(coeff, x, y)))
                   for x in cols for y in cols if x != y or cols[x] >= 2)
        assert 16*len(freqs)*best*best >= 8**2
        # Recompute the quadratic form via its matrix entries n*Pi_ij.
        kernel = transform([int(i in freqs) for i in range(n)])
        assert kernel[0] == len(freqs) and sum(x*x for x in kernel) == n*len(freqs)
        direct = sum(c*sum(y[i] * y[i ^ j] * k for j, k in enumerate(kernel) if k
                           for i in range(n)) for c, y in zip(coeff, words))
        assert direct == signed_energy
        print("PASS field support: 256 residue tuples, 1024 drop tests, 128 histories, rank 207 projector")



    for check in (six_bit_tables, code_tests, witness_tests, phase_tests,
                  protection_tests, layout_tests, conversion_tests, rounding_tests,
                  field_projection_tests):
        check()
    print("All finite checks passed. General bounds are analytic.")


def run():
    if not __debug__:
        raise SystemExit("Run without -O so that assertions are enabled.")
    for suite in (
        foundations,
        full_transformation,
        permutation_width,
        monoids_and_regularity,
        adaptive_and_hitting,
        fourier_growth,
        group_blocks,
        transformation_blocks,
        powering,
        signed_rules,
    ):
        print("\n" + suite.__name__.replace("_", " ").capitalize(), flush=True)
        suite()
        gc.collect()
    print("PASS: all ten finite suites completed.")


if __name__ == "__main__":
    run()
