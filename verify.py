#!/usr/bin/env python3
"""Finite examples and parameter stress tests for sparse-probe matrix rigidity.

Python 3.8 or later, standard library only. Field and list calculations use
integers. Comparisons with exponential and logarithmic bounds use floats.
"""

from fractions import Fraction
from itertools import combinations, product
from math import ceil, comb, exp, isqrt, log


class Field:
    """Small polynomial-basis fields, with integer labels in base p."""

    def __init__(self, p, modulus):
        self.p = p
        self.degree = len(modulus)   # coefficients below the leading monomial
        self.q = p ** self.degree
        self.elements = range(self.q)
        self.nonzero = range(1, self.q)
        self.digits = [tuple(x // p**i % p for i in range(self.degree))
                       for x in self.elements]

        def encode(digits):
            return sum((a % p) * p**i for i, a in enumerate(digits))

        def multiply(a, b):
            coefficients = [0] * (2 * self.degree - 1)
            for i, u in enumerate(a):
                for j, v in enumerate(b):
                    coefficients[i+j] += u*v
            for i in reversed(range(self.degree, len(coefficients))):
                for j, c in enumerate(modulus):
                    coefficients[i-self.degree+j] -= coefficients[i]*c
            return encode(coefficients[:self.degree])

        self.add = [[encode(u+v for u, v in zip(a, b)) for b in self.digits]
                    for a in self.digits]
        self.mul = [[multiply(a, b) for b in self.digits] for a in self.digits]
        self.neg = [row.index(0) for row in self.add]
        self.inv = [None] + [self.mul[c].index(1) for c in self.nonzero]

    def dot(self, a, b):
        out = 0
        for x, y in zip(a, b):
            out = self.add[out][self.mul[x][y]]
        return out

    def rank(self, rows):
        basis = {}
        for row in rows:
            row = list(row)
            for j in range(len(row)):
                if not row[j]:
                    continue
                if j not in basis:
                    basis[j] = [self.mul[self.inv[row[j]]][x] for x in row]
                    break
                c = self.neg[row[j]]
                row = [self.add[u][self.mul[c][v]] for u, v in zip(row, basis[j])]
        return len(basis)


def test_character_fibres():
    for p, f in [(2, (1, 1)), (2, (1, 1, 0)), (3, (1, 0))]:
        field = Field(p, f)
        for z in field.nonzero:
            images = [field.mul[z][c] for c in field.nonzero]
            assert sorted(images) == list(field.nonzero)
            for functional in field.digits[1:]:
                counts = [0]*p
                for value in images:
                    exponent = sum(x*y for x, y in zip(functional, field.digits[value]))
                    counts[exponent % p] += 1
                assert counts == [field.q//p-1] + [field.q//p]*(p-1)


def phase_statistics(counts):
    """Twice the real part and the squared modulus of a sum of p-th roots."""
    if len(counts) == 2:
        signed = counts[0]-counts[1]
        return 2*signed, signed**2
    a, b, c = counts
    return 2*a-b-c, a*a+b*b+c*c-a*b-b*c-c*a


def phase_pair(field, x, y):
    bins = [0]*field.p
    for u, v in zip(x, y):
        # The constant coefficient is a nonzero prime-field linear functional.
        bins[field.add[u][field.neg[v]] % field.p] += 1
    return phase_statistics(bins)


def test_paley():
    popcount = getattr(int, 'bit_count', lambda n: bin(n).count('1'))
    for prime, max_support in [(5, 4), (7, 4), (17, 8), (31, 4), (61, 2)]:
        columns = [sum(1 << x for x in range(prime)
                       if pow((x+y) % prime, (prime-1)//2, prime) == prime-1)
                   for y in range(prime)]
        for weight in range(1, max_support+1):
            for support in combinations(range(prime), weight):
                word = 0
                for j in support:
                    word ^= columns[j]
                signed = prime-2*popcount(word)
                correction = sum(1-2*((word >> ((-j) % prime)) & 1) for j in support)
                assert (signed-correction)**2 <= (weight-1)**2*prime

        # Sample with replacement. The even power permits concentrated errors.
        k = 2 if prime != 5 else 4
        error = [1 | (1 << ((j+1) % prime)) if j % 4 == 0 else 1
                 for j in range(prime)]
        row_errors = [sum((col >> x) & 1 for col in error) for x in range(prime)]
        signed_sum = 0
        for indices in product(range(prime), repeat=k):
            word = 0
            for j in indices:
                word ^= error[j]
            signed_sum += prime-2*popcount(word)
        assert signed_sum == sum((prime-2*d)**k for d in row_errors)
        assert signed_sum*prime**(k-1) >= (prime**2-2*sum(row_errors))**k

    # Direct extension-field variant. Distinct quadratics have no zero at
    # a field point. Check the actual weighted sum and its Weil bound.
    Q = 7
    quadratics = [(a, b) for a, b in product(range(Q), repeat=2)
                  if all((x*x+a*x+b) % Q for x in range(Q))]
    for field in [Field(2, (1, 1)), Field(3, (1, 0))]:
        p = field.p
        index = {pow(3, j, Q): j % p for j in range(Q-1)}
        columns = []
        for y in range(Q):
            values = []
            for x in range(Q):
                log_values = [index[(x*x+a*x+b) % Q] for a, b in quadratics[2*y:2*y+2]]
                values.append(log_values[0]+p*log_values[1])
            columns.append(values)
        for support in combinations(range(Q), 2):
            for weights in product(field.nonzero, repeat=2):
                factors = []
                for y, c in zip(support, weights):
                    for j, gamma in enumerate((1, p)):
                        power = field.mul[c][gamma] % p
                        if power:
                            factors.append((*quadratics[2*y+j], power))
                counts = [0]*p
                for x in range(Q):
                    exponent = field.dot(weights, [columns[y][x] for y in support]) % p
                    value = 1
                    for a, b, power in factors:
                        value = value*pow((x*x+a*x+b) % Q, power, Q) % Q
                    assert index[value] == exponent
                    counts[exponent] += 1
                assert factors and phase_statistics(counts)[1] <= (2*len(factors)-1)**2*Q


def test_projection():
    f4, f2 = Field(2, (1, 1)), Field(2, (0,))
    a = [[1, 0, 1], [0, 1, 1], [1, 1, 0]]
    for u, v in product(product(f4.elements, repeat=3), repeat=2):
        approx = [[f4.mul[x][y] for y in v] for x in u]
        projected = [[x % 2 for x in row] for row in approx]
        assert f2.rank(projected) <= 2*f4.rank(approx)
        assert sum(x != y for ar, lr in zip(a, projected) for x, y in zip(ar, lr)) <= sum(
            x != y for ar, lr in zip(a, approx) for x, y in zip(ar, lr))


def support_counts(field, row):
    """Number of probes of each weight giving each possible row output."""
    n = len(row)
    counts = [[0]*field.q for _ in range(n+1)]
    counts[0][0] = 1
    for j, entry in enumerate(row):
        for s in reversed(range(j+1)):
            for value, count in enumerate(counts[s]):
                if count:
                    for c in field.nonzero:
                        result = field.add[value][field.mul[c][entry]]
                        counts[s+1][result] += count
    return counts


def test_probes(field):
    n, k, q, p = 13, 2, field.q, field.p
    degree = 1
    while q**degree <= n:
        degree += 1
    # A small parity check detects every probe of weight at most two.
    columns = [tuple(i//q**j % q for j in range(degree)) for i in range(1, n+1)]
    if q != 2:
        columns = [(1,)+v for v in columns]
    m = len(columns[0])
    encoder = [(0,)*m]
    for i in range(m):
        for c in ((1, 2) if q == 4 else (1,)):
            encoder.append(tuple(c if i == j else 0 for j in range(m)))
    for row in product(field.elements, repeat=m):
        if len(encoder) == n:
            break
        if row not in encoder:
            encoder.append(row)
    gm = [[field.dot(row, col) for col in columns] for row in encoder]
    zero = (0,)*n
    encoder_bias_sq = max(phase_pair(field, [field.dot(row, v) for row in encoder], zero)[1]
                          for v in product(field.elements, repeat=m) if any(v))
    assert encoder_bias_sq < n*n
    rho = Fraction(k, 2*n)
    mass = [comb(n, s)*rho**s*(1-rho)**(n-s) for s in range(n+1)]
    inside = [s for s in range(n+1) if k <= 4*s and s <= k]
    hbad = 1-sum(mass[s] for s in inside)
    assert sum(mass) == 1
    base = 1-rho*q/(q-1)
    # The perturbations include a field value annihilated by the chosen
    # additive character before multiplication by the random coefficient.
    near = [row[:] for row in gm]
    near[0][0] = field.add[near[0][0]][2 if q == 4 else 1]
    rank_one = [[field.mul[x % q][(y+1) % q] for y in range(n)] for x in range(n)]
    prime_log = {pow(2, j, n): j % p for j in range(n-1)}
    paley = [[prime_log.get((x+y) % n, 0) for y in range(n)] for x in range(n)]
    for matrix, approx in [(gm, near), (gm, rank_one), (paley, rank_one)]:
        twice_real = [0]*(n+1)
        error_count = 0
        for ar, lr in zip(matrix, approx):
            row = [field.add[x][field.neg[y]] for x, y in zip(ar, lr)]
            d = sum(x != 0 for x in row)
            error_count += d
            expectation = Fraction(0)
            for s, distribution in enumerate(support_counts(field, row)):
                labels = comb(n, s)*(q-1)**s
                assert sum(distribution) == labels
                bins = [sum(distribution[c::p]) for c in range(p)]
                if p == 3:
                    assert bins[1] == bins[2]
                real2 = phase_statistics(bins)[0]
                twice_real[s] += real2
                expectation += mass[s]*Fraction(real2, 2*labels)
            assert expectation == base**d
        averages = [Fraction(v, 2*n*comb(n, s)*(q-1)**s) for s, v in enumerate(twice_real)]
        mean = sum(w*x for w, x in zip(mass, averages))
        signal = exp(-1.5*k*error_count/n**2)
        assert float(mean)+1e-12 >= float(base)**(error_count/n) >= signal-1e-12
        conditional = sum(mass[s]*averages[s] for s in inside)/(1-hbad)
        assert conditional >= (mean-hbad)/(1-hbad)
        assert max(averages[s] for s in inside) >= conditional
        if matrix is gm and approx is near:
            assert float(hbad) < signal/2 and float(conditional) >= signal/2

        words, centers = [], []
        for s in inside:
            direct = 0
            for indices in combinations(range(n), s):
                for weights in product(field.nonzero, repeat=s):
                    def image(rows):
                        return tuple(field.dot([row[j] for j in indices], weights) for row in rows)
                    a_word, l_word = image(matrix), image(approx)
                    direct += phase_pair(field, a_word, l_word)[0]
                    if s == 1 and (matrix is gm or weights[0] < p):
                        words.append(a_word)
                        centers.append(l_word)
            assert direct == twice_real[s]
        assert len(set(centers)) <= q**field.rank(approx)
        mu_sq = max(phase_pair(field, v, w)[1] for i, v in enumerate(words) for w in words[:i])
        assert mu_sq < n*n
        if matrix is gm:
            assert mu_sq <= encoder_bias_sq
        for z in set(words+centers+[zero]):
            overlaps = [phase_pair(field, v, z)[0] for v in words]
            for t in [Fraction(1, 2), Fraction(2, 3), Fraction(7, 8), Fraction(1)]:
                size = sum(value >= 2*n*t for value in overlaps)
                # J^2 t^2 - J <= J(J-1) mu. Square only if the left side is positive.
                excess = size*size*t*t-size
                if excess > 0:
                    assert (n*excess)**2 <= (size*(size-1))**2*mu_sq


def ceil_root(value, degree):
    if value == 0:
        return 0
    lo, hi = 0, 1 << ((value.bit_length()+degree-1)//degree)
    while hi-lo > 1:
        mid = (lo+hi)//2
        if mid**degree >= value:
            hi = mid
        else:
            lo = mid
    return hi


def test_conditional_encoder():
    """Build a small inner encoder using the exact conditional tail numerators."""
    a, h = 3, 48
    words = range(1, 2**a)
    u = ceil_root(h*(a+2), 2)
    limit = h//2+u
    hits = {z: [0, 0] for z in words}
    rows = []
    for index in range(h):
        left = h-index-1
        tails = [sum(comb(left, j) for j in range(max(0, limit+1-c), left+1))
                 for c in range(index+3)]
        def cost(row):
            total = 0
            for z in words:
                parity = bin(row & z).count('1') % 2
                total += sum(tails[hits[z][v]+(v == parity)] for v in (0, 1))
            return total
        row = min(range(2**a), key=cost)
        assert cost(row) < 2**left
        rows.append(row)
        for z in words:
            hits[z][bin(row & z).count('1') % 2] += 1
    assert all(max(pair) <= limit for pair in hits.values())
    assert all(sum(bin(row & z).count('1') % 2 for row in rows) == hits[z][1] for z in words)


def test_concatenated_check():
    """A binary greedy inner code and a four-symbol Reed--Solomon outer code."""
    h = 10
    popcount = getattr(int, 'bit_count', lambda n: bin(n).count('1'))
    words = range(1 << h)
    survivors = [v for v in words if 0 < popcount(v) <= 2]
    j = (len(survivors)-1).bit_length()+1
    checks = []
    for _ in range(j):
        parity = lambda row, v: popcount(row & v) % 2
        row = min(words, key=lambda r: sum(not parity(r, v) for v in survivors))
        next_words = [v for v in survivors if not parity(row, v)]
        assert 2*len(next_words) <= len(survivors)
        checks.append(row)
        survivors = next_words
    assert not survivors and h-j == 3
    # Choose a three-dimensional subcode and label it linearly by F8.
    symbols = [0]
    for v in words:
        if len(symbols) == 8:
            break
        if v not in symbols and all(popcount(c & v) % 2 == 0 for c in checks):
            symbols += [v ^ w for w in symbols]
    assert len(symbols) == 8 and min(map(popcount, symbols[1:])) >= 3
    field = Field(2, (1, 1, 0))
    def encode(a, b):
        return sum(symbols[field.add[a][field.mul[x][b]]] << (h*x) for x in range(4))
    code = [encode(a, b) for a, b in product(field.elements, repeat=2)]
    assert len(set(code)) == 64 and min(map(popcount, code[1:])) >= 9
    n = 43   # three terminal zero positions
    # Reduce a generator to systematic form, then read off parity checks.
    basis = [encode(1 << i, 0) for i in range(3)] + [encode(0, 1 << i) for i in range(3)]
    pivots = []
    for col in range(n):
        hrow = len(pivots)
        index = next((j for j in range(hrow, len(basis)) if (basis[j] >> col) & 1), None)
        if index is None:
            continue
        basis[hrow], basis[index] = basis[index], basis[hrow]
        for j in range(len(basis)):
            if j != hrow and (basis[j] >> col) & 1:
                basis[j] ^= basis[hrow]
        pivots.append(col)
    checks = []
    for col in range(n):
        if col not in pivots:
            checks.append((1 << col) | sum(((row >> col) & 1) << pivot
                                          for row, pivot in zip(basis, pivots)))
    assert len(checks) == n-6
    assert all(popcount(c & v) % 2 == 0 for c in checks for v in code)
    syndromes = [sum(((c >> col) & 1) << j for j, c in enumerate(checks)) for col in range(n)]
    pairs = [x ^ y for x, y in combinations(syndromes, 2)]
    assert len(set([0]+syndromes+pairs)) == 1+n+comb(n, 2)


def test_parameters():
    for k in [128, 256]:
        n = 4*k
        tail = Fraction(sum(comb(n, s)*7**(n-s) for s in range(n+1) if 4*s < k or s > k),
                        8**n)
        assert 0 < float(tail) <= 2*exp(-k/16) <= exp(-2)/4
    for n in [128, 257, 1024]:
        for k in [32, n//4]:
            d = k//16
            assert comb(n+d-1, d)**2 <= comb(n, k)
        for q in [2, 3, 4, 9]:
            for r in (2, 3, 7):
                admissible = [k for k in range(1, n//4+1) if n**k >= k**k*q**(8*r)]
                if admissible and admissible[0] >= 2:
                    k = admissible[0]
                    assert n**(k-1) < (k-1)**(k-1)*q**(8*r)
                    assert n**k < k**k*q**(16*r)
    # Sample asymptotic margins for a polynomial and a quasilinear support
    # cutoff. The latter uses the exact integer proxy N / ceil(log_2 N)^3.
    outcomes = set()
    for bits, q in product([16, 128, 256, 512, 1024], [2, 3, 4]):
        n = 1 << bits
        a = 1
        while q**a < n:
            a += 1
        for cap in [isqrt(n), n//bits**3]:
            if not cap:
                continue
            m = 2*cap*a
            d, H = (m+a-1)//a, (a+2)*(q-1).bit_length()
            outer = min(n, max(d, ceil_root((d*d*n+H-1)//H, 3)))
            h = n//outer
            u = ceil_root(h*H, 2)
            bound = Fraction(d-1, outer)+Fraction(2*q*u, h)+Fraction(n-outer*h, n)
            b = -log(float(bound))
            kmin = 8*log(q)*ceil(log(n)**2)/log(n)
            ratio_log = log(n)-log(cap)
            fits = b >= 8 and kmin >= 16*(b+1) and ratio_log >= 8*log(q)
            outcomes.add(fits)
            if fits:
                assert log(2)-kmin/16 <= -b/4-log(4)
                assert -b <= -b/2-log(32)
                assert kmin*ratio_log/8 > 3*b/4+log(128)
    assert outcomes == {False, True}
    for bits in (128, 256, 512, 1024):
        n, r = 1 << bits, 1 << (bits//8)
        k = (10*r+bits-1)//bits
        b = log(n)/4
        assert k >= 16*(b+1) and k <= r and 4*k <= isqrt(n)//ceil_root(n, 4)
        assert k*(log(n)-log(k)) >= 8*r*log(2)
        assert k*6*log(2)*bits*bits <= 512*b*r


def main():
    if not __debug__:
        raise SystemExit("Run with Python assertions enabled.")
    test_character_fibres()
    print("PASS  All nonzero multipliers and additive characters over F4, F8 and F9")
    test_paley()
    test_projection()
    print("PASS  Paley sums, binary replacement probes, quadratic construction and projection")
    for p, modulus in [(2, (0,)), (3, (0,)), (2, (1, 1))]:
        test_probes(Field(p, modulus))
    print("PASS  Exact Bernoulli identities, fixed-weight lists, small GM products")
    test_conditional_encoder()
    test_concatenated_check()
    test_parameters()
    print("PASS  Conditional encoder, concatenated parity check, exact tails and rank margins")


if __name__ == '__main__':
    main()
