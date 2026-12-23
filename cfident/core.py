"""Exact counterfactual identification bounds for binary SCMs.

Model (defined by this lab, inspired by arXiv:2612.36892 abstract only):
a structural causal model in *response-function* (canonical) form.  Every
node v has a deterministic function f_v of its parents; a *type* is one
choice of function per node, and q is an arbitrary probability distribution
over types.  Arbitrary q means arbitrary latent confounding between the
functions.  Optional extra assumptions:

- monotonicity of a one-parent node: its function is not (1, 0);
- exogeneity of a parentless root r: the value of r is independent of all
  other functions.  Given P(r = 1) from the observational distribution
  this is a set of *linear* constraints on q, because
  q(r=0, rest) / P(r=0) = q(r=1, rest) / P(r=1).

The observational distribution fixes linear equality constraints on q
(one per cell), and every (joint / conditional-on-factual-evidence)
counterfactual query below is linear in q -- for a conditional query the
denominator is the probability of factual evidence, already fixed by the
observational distribution.  Sharp bounds are therefore exact linear
programs, solved here with a two-phase simplex over ``Fraction`` (Bland's
rule), and every optimum can ship a dual certificate y with
A^T y >= c and b.y = optimum, which proves optimality independently of
the solver.  A vertex-enumeration oracle is included for small models.
"""

from fractions import Fraction
from itertools import combinations, product

F = Fraction


class Infeasible(Exception):
    pass


# --------------------------------------------------------------------------
# Exact LP: maximise c.x subject to A x = b, x >= 0.
# --------------------------------------------------------------------------

def _pivot(T, rhs, basis, row, col):
    piv = T[row][col]
    T[row] = [v / piv for v in T[row]]
    rhs[row] = rhs[row] / piv
    for i in range(len(T)):
        if i != row and T[i][col] != 0:
            factor = T[i][col]
            T[i] = [a - factor * b for a, b in zip(T[i], T[row])]
            rhs[i] = rhs[i] - factor * rhs[row]
    basis[row] = col


def _simplex_phase(T, rhs, basis, cost, allowed):
    """Maximise cost.x over the tableau; Bland's rule. Mutates T/rhs/basis."""
    m = len(T)
    n = len(cost)
    while True:
        entering = None
        basic = set(basis)
        for j in range(n):
            if j in basic or j not in allowed:
                continue
            rc = cost[j] - sum(cost[basis[i]] * T[i][j] for i in range(m))
            if rc > 0:
                entering = j
                break
        if entering is None:
            return sum(cost[basis[i]] * rhs[i] for i in range(m))
        leave = None
        best = None
        for i in range(m):
            if T[i][entering] > 0:
                ratio = rhs[i] / T[i][entering]
                key = (ratio, basis[i])
                if best is None or key < best:
                    best = key
                    leave = i
        if leave is None:
            raise Infeasible("unbounded LP")
        _pivot(T, rhs, basis, leave, entering)


def lp_max(c, A, b):
    """Exact max of c.x s.t. A x = b, x >= 0.  Returns (value, x)."""
    c = [F(v) for v in c]
    A = [[F(v) for v in row] for row in A]
    b = [F(v) for v in b]
    m = len(A)
    n = len(c)
    # Make rhs nonnegative.
    for i in range(m):
        if b[i] < 0:
            b[i] = -b[i]
            A[i] = [-v for v in A[i]]
    # Phase 1: artificial variables n .. n+m-1.
    T = [row[:] + [F(1) if k == i else F(0) for k in range(m)]
         for i, row in enumerate(A)]
    rhs = b[:]
    basis = [n + i for i in range(m)]
    cost1 = [F(0)] * n + [F(-1)] * m
    val1 = _simplex_phase(T, rhs, basis, cost1, set(range(n + m)))
    if val1 < 0:
        raise Infeasible("no feasible q for these constraints")
    # Drive artificials out of the basis / drop redundant rows.
    keep_rows = []
    for i in range(m):
        if basis[i] >= n:
            pivot_col = None
            for j in range(n):
                if T[i][j] != 0:
                    pivot_col = j
                    break
            if pivot_col is None:
                continue  # redundant row (rhs must be 0)
            _pivot(T, rhs, basis, i, pivot_col)
        keep_rows.append(i)
    T = [T[i][:n] for i in keep_rows]
    rhs = [rhs[i] for i in keep_rows]
    basis = [basis[i] for i in keep_rows]
    value = _simplex_phase(T, rhs, basis, c, set(range(n)))
    x = [F(0)] * n
    for i, var in enumerate(basis):
        x[var] = rhs[i]
    return value, x


def lp_max_certified(c, A, b):
    """lp_max plus a dual certificate y: A^T y >= c and b.y = optimum."""
    value, x = lp_max(c, A, b)
    m = len(A)
    n = len(c)
    # Dual: min b.y s.t. A^T y >= c, y free.  y = u - v, slack s >= 0:
    # A^T (u - v) - s = c, maximise -b.(u - v).
    rows = []
    for j in range(n):
        row = [F(A[i][j]) for i in range(m)] + [F(-A[i][j]) for i in range(m)]
        row += [F(-1) if k == j else F(0) for k in range(n)]
        rows.append(row)
    dcost = [F(-b[i]) for i in range(m)] + [F(b[i]) for i in range(m)]
    dcost += [F(0)] * n
    _, sol = lp_max(dcost, rows, [F(v) for v in c])
    y = [sol[i] - sol[m + i] for i in range(m)]
    if not verify_certificate(c, A, b, value, y):
        raise AssertionError("dual certificate failed verification")
    return value, x, y


def verify_certificate(c, A, b, value, y):
    """Independent optimality check: dual feasibility + strong duality."""
    if sum(F(b[i]) * y[i] for i in range(len(b))) != value:
        return False
    for j in range(len(c)):
        if sum(F(A[i][j]) * y[i] for i in range(len(b))) < F(c[j]):
            return False
    return True


def _solve_square(M, rhs):
    """Exact Gaussian elimination; returns None if singular."""
    n = len(M)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(M)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if aug[r][col] != 0:
                piv = r
                break
        if piv is None:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                aug[r] = [a - factor * bb for a, bb in zip(aug[r], aug[col])]
    return [aug[i][n] for i in range(n)]


def lp_max_vertex_oracle(c, A, b):
    """Brute-force optimum over all bases (small LPs only)."""
    m = len(A)
    n = len(c)
    best = None
    for cols in combinations(range(n), m):
        M = [[F(A[i][j]) for j in cols] for i in range(m)]
        sol = _solve_square(M, [F(v) for v in b])
        if sol is None or any(v < 0 for v in sol):
            continue
        val = sum(F(c[j]) * sol[k] for k, j in enumerate(cols))
        if best is None or val > best:
            best = val
    if best is None:
        raise Infeasible("vertex oracle found no feasible vertex")
    return best


# --------------------------------------------------------------------------
# Response-function SCM.
# --------------------------------------------------------------------------

def _functions(k, monotone=False):
    out = []
    for bits in product([0, 1], repeat=2 ** k):
        if monotone and k == 1 and bits == (1, 0):
            continue
        out.append(bits)
    return out


class Model:
    """Binary SCM in response-function form.

    nodes: topological order. parents: dict node -> list of parents.
    monotone_nodes: one-parent nodes whose function may not be (1, 0).
    """

    def __init__(self, nodes, parents, monotone_nodes=()):
        self.nodes = list(nodes)
        self.parents = {n: list(parents.get(n, [])) for n in self.nodes}
        self.fl = [_functions(len(self.parents[n]), n in monotone_nodes)
                   for n in self.nodes]
        self.types = list(product(*[range(len(f)) for f in self.fl]))

    def evaluate(self, t, do=None):
        do = do or {}
        val = {}
        for i, node in enumerate(self.nodes):
            if node in do:
                val[node] = do[node]
                continue
            idx = 0
            for p in self.parents[node]:
                idx = idx * 2 + val[p]
            val[node] = self.fl[i][t[i]][idx]
        return val

    def cell(self, t):
        val = self.evaluate(t)
        return tuple(val[n] for n in self.nodes)

    def constraints(self, obs, exog_root=None):
        """Equality constraints A q = b from an observational distribution.

        obs: dict cell (tuple in self.nodes order) -> Fraction probability.
        exog_root: parentless node independent of all other functions.
        """
        cells = list(product([0, 1], repeat=len(self.nodes)))
        A, b = [], []
        type_cells = [self.cell(t) for t in self.types]
        for cell in cells:
            A.append([F(1) if tc == cell else F(0) for tc in type_cells])
            b.append(F(obs.get(cell, 0)))
        if exog_root is not None:
            if self.parents[exog_root]:
                raise ValueError("exog_root must be parentless")
            ri = self.nodes.index(exog_root)
            p1 = sum(F(p) for cell, p in obs.items() if cell[ri] == 1)
            if p1 == 0 or p1 == 1:
                raise ValueError("exog_root needs 0 < P(root=1) < 1")
            groups = {}
            for j, t in enumerate(self.types):
                rest = tuple(t[i] for i in range(len(t)) if i != ri)
                rv = self.fl[ri][t[ri]][0]
                groups.setdefault(rest, {})[rv] = j
            for d in groups.values():
                if 0 in d and 1 in d:
                    row = [F(0)] * len(self.types)
                    # p1 * q(root=0, rest) = (1 - p1) * q(root=1, rest)
                    row[d[0]] = p1
                    row[d[1]] = -(1 - p1)
                    A.append(row)
                    b.append(F(0))
        return A, b

    def bounds(self, obs, query, exog_root=None, certified=False):
        """Sharp (lo, hi) for E_q[query(type)] over all compatible q."""
        A, b = self.constraints(obs, exog_root)
        c = [F(query(t)) for t in self.types]
        if certified:
            hi, _, _ = lp_max_certified(c, A, b)
            neg_hi, _, _ = lp_max_certified([-v for v in c], A, b)
        else:
            hi, _ = lp_max(c, A, b)
            neg_hi, _ = lp_max([-v for v in c], A, b)
        return -neg_hi, hi

    def conditional_bounds(self, obs, evidence, query, exog_root=None):
        """Bounds for P(query and evidence) / P(evidence).

        evidence: dict node -> value (factual).  query: type -> 0/1.
        The denominator is fixed by obs, so this stays an exact LP.
        """
        p_ev = sum(F(p) for cell, p in obs.items()
                   if all(cell[self.nodes.index(n)] == v
                          for n, v in evidence.items()))
        if p_ev == 0:
            raise ValueError("evidence has probability zero: "
                             "conditional counterfactual undefined")
        def numerator(t):
            val = self.evaluate(t)
            if any(val[n] != v for n, v in evidence.items()):
                return 0
            return query(t)
        lo, hi = self.bounds(obs, numerator, exog_root)
        return lo / p_ev, hi / p_ev


def obs_from_q(model, q):
    """Observational distribution induced by a type distribution q (dict)."""
    obs = {}
    for t, p in q.items():
        if p:
            obs[model.cell(t)] = obs.get(model.cell(t), F(0)) + F(p)
    return obs


def query_value(model, q, query):
    return sum(F(p) * query(t) for t, p in q.items())


# Standard models -----------------------------------------------------------

def xy_model(monotone=False):
    return Model(["X", "Y"], {"X": [], "Y": ["X"]},
                 monotone_nodes={"Y"} if monotone else ())


def iv_model(monotone=False):
    return Model(["Z", "X", "Y"], {"Z": [], "X": ["Z"], "Y": ["X"]},
                 monotone_nodes={"X", "Y"} if monotone else ())


def frontdoor_model():
    return Model(["X", "M", "Y"], {"X": [], "M": ["X"], "Y": ["M"]})


# --------------------------------------------------------------------------
# DAG census and Markov equivalence classes (no latent variables).
# --------------------------------------------------------------------------

def all_dags(n):
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    out = []
    for mask in range(1 << len(pairs)):
        edges = frozenset(pairs[k] for k in range(len(pairs))
                          if mask >> k & 1)
        if _acyclic(n, edges):
            out.append(edges)
    return out


def _acyclic(n, edges):
    # Kahn's algorithm.
    indeg = [0] * n
    children = [[] for _ in range(n)]
    for a, b in edges:
        indeg[b] += 1
        children[a].append(b)
    queue = [i for i in range(n) if indeg[i] == 0]
    seen = 0
    while queue:
        v = queue.pop()
        seen += 1
        for w in children[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                queue.append(w)
    return seen == n


def mec_key(n, edges):
    """Skeleton + v-structures: the Markov equivalence class signature."""
    skeleton = frozenset(frozenset(e) for e in edges)
    vstructs = set()
    for b in range(n):
        parents = [a for a in range(n) if (a, b) in edges]
        for a, c in combinations(sorted(parents), 2):
            if frozenset((a, c)) not in skeleton:
                vstructs.add((a, b, c))
    return skeleton, frozenset(vstructs)


def mec_census(n):
    classes = {}
    for edges in all_dags(n):
        classes.setdefault(mec_key(n, edges), []).append(edges)
    return classes


def do_probability(n, edges, obs, intervention, target):
    """P(target=1 | do(intervention)) from obs via truncated factorisation.

    obs: dict assignment tuple (nodes 0..n-1) -> Fraction, strictly
    positive on every parent configuration that is needed.  CPTs are read
    off the observational distribution, which is exact for a known DAG
    with no latent confounding.
    """
    parents = {v: sorted(a for a in range(n) if (a, v) in edges)
               for v in range(n)}
    total = F(0)
    for assign in product([0, 1], repeat=n):
        if any(assign[v] != val for v, val in intervention.items()):
            continue
        prob = F(1)
        for v in range(n):
            if v in intervention:
                continue
            pa = parents[v]
            num = sum(F(p) for cell, p in obs.items()
                      if cell[v] == assign[v]
                      and all(cell[a] == assign[a] for a in pa))
            den = sum(F(p) for cell, p in obs.items()
                      if all(cell[a] == assign[a] for a in pa))
            if den == 0:
                raise ValueError("positivity violated in do_probability")
            prob *= num / den
        if assign[target] == 1:
            total += prob
    return total
