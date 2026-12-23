"""Benchmark tables for cfident-lab.  Run: python3 -m benchmarks.bench"""
from fractions import Fraction as F

from cfident.core import (
    Infeasible, Model, do_probability, frontdoor_model, iv_model,
    mec_census, mec_key, obs_from_q, query_value, xy_model,
)


def ate(m):
    return lambda t: m.evaluate(t, {"X": 1})["Y"] - m.evaluate(t, {"X": 0})["Y"]


def pns(m):
    return lambda t: int(m.evaluate(t, {"X": 1})["Y"] == 1
                         and m.evaluate(t, {"X": 0})["Y"] == 0)


def fmt(bounds):
    lo, hi = bounds
    return f"[{lo}, {hi}] width {hi - lo}"


OBS_XY = {(0, 0): F(3, 10), (0, 1): F(1, 5), (1, 0): F(1, 10),
          (1, 1): F(2, 5)}


def table1_regimes():
    print("== 1. XY regimes, obs P00=3/10 P01=1/5 P10=1/10 P11=2/5 ==")
    xy, xym = xy_model(), xy_model(monotone=True)
    regimes = [("arbitrary confounding", xy, None),
               ("monotone Y", xym, None),
               ("X exogenous", xy, "X"),
               ("monotone + exogenous", xym, "X")]
    for name, m, exog in regimes:
        print(f"  {name:24s} ATE {fmt(m.bounds(OBS_XY, ate(m), exog_root=exog))}"
              f"   PNS {fmt(m.bounds(OBS_XY, pns(m), exog_root=exog))}")


def table2_census():
    print("== 2. Census of observational distributions on a grid (XY) ==")
    xy, xym = xy_model(), xy_model(monotone=True)
    for D in (4, 6, 8, 10):
        widths, mono_widths, exog_pns, count = [], [], [], 0
        for a in range(D + 1):
            for b in range(D + 1 - a):
                for c_ in range(D + 1 - a - b):
                    d = D - a - b - c_
                    obs = {(0, 0): F(a, D), (0, 1): F(b, D),
                           (1, 0): F(c_, D), (1, 1): F(d, D)}
                    count += 1
                    lo, hi = xy.bounds(obs, ate(xy))
                    widths.append(hi - lo)
                    lo, hi = xym.bounds(obs, ate(xym))
                    mono_widths.append(hi - lo)
                    if 0 < a + b < D:  # exogeneity needs 0 < P(X=1) < 1
                        lo, hi = xy.bounds(obs, pns(xy), exog_root="X")
                        exog_pns.append(hi - lo)
        print(f"  D={D:2d} n={count:3d} ATE width mean "
              f"{float(sum(widths)/count):.3f} max {max(widths)} | "
              f"mono ATE mean {float(sum(mono_widths)/count):.3f} | "
              f"exog PNS mean {float(sum(exog_pns)/len(exog_pns)):.3f} "
              f"max {max(exog_pns)}")


def iv_truth():
    joint = {((0, 0), (0, 0)): F(15, 100), ((0, 0), (0, 1)): F(5, 100),
             ((0, 0), (1, 1)): F(10, 100), ((0, 1), (0, 0)): F(5, 100),
             ((0, 1), (0, 1)): F(20, 100), ((0, 1), (1, 0)): F(5, 100),
             ((0, 1), (1, 1)): F(10, 100), ((1, 0), (0, 1)): F(5, 100),
             ((1, 0), (1, 1)): F(5, 100), ((1, 1), (0, 0)): F(5, 100),
             ((1, 1), (0, 1)): F(5, 100), ((1, 1), (1, 1)): F(10, 100)}
    iv = iv_model()
    q = {}
    for t in iv.types:
        p = F(1, 2) * joint.get((iv.fl[1][t[1]], iv.fl[2][t[2]]), F(0))
        if p:
            q[t] = p
    return iv, q, obs_from_q(iv, q)


def table3_iv():
    print("== 3. Instrument Z->X->Y, latent X-Y confounding, true ATE 3/10 ==")
    iv, q, obs = iv_truth()
    mono = iv_model(monotone=True)
    print(f"  arbitrary q        ATE {fmt(iv.bounds(obs, ate(iv)))}")
    print(f"  Z exogenous        ATE {fmt(iv.bounds(obs, ate(iv), exog_root='Z'))}")
    print(f"  mono + Z exogenous ATE {fmt(mono.bounds(obs, ate(mono), exog_root='Z'))}")
    share = mono.bounds(obs, lambda t: int(mono.fl[1][t[1]] == (0, 1)),
                        exog_root="Z")
    numer = mono.bounds(obs, lambda t: (mono.evaluate(t, {"X": 1})["Y"]
                                        - mono.evaluate(t, {"X": 0})["Y"])
                        if mono.fl[1][t[1]] == (0, 1) else 0, exog_root="Z")
    print(f"  complier share {fmt(share)}, complier effect numerator "
          f"{fmt(numer)}, LATE = {numer[0] / share[0]} (Wald)")
    nested = lambda t: iv.evaluate(t, {"X": iv.evaluate(t, {"Z": 1})["X"]})["Y"]
    print(f"  nested P(Y_{{X_{{Z=1}}}}=1) arbitrary {fmt(iv.bounds(obs, nested))}"
          f"  Z-exog {fmt(iv.bounds(obs, nested, exog_root='Z'))}")


def table4_iv_strength():
    print("== 4. IV strength sweep (complier share s, defiers fixed 1/10) ==")
    # (fx, fy) joint: compliers have fy=(0,1) w.p. 1/2 of their mass etc.
    for s in (F(1, 10), F(2, 10), F(3, 10), F(4, 10), F(5, 10)):
        rest = 1 - s - F(1, 10)  # never + always split evenly
        joint = {((0, 1), (0, 1)): s / 2, ((0, 1), (0, 0)): s / 4,
                 ((0, 1), (1, 1)): s / 4,
                 ((1, 0), (0, 1)): F(1, 20), ((1, 0), (1, 1)): F(1, 20),
                 ((0, 0), (0, 0)): rest / 4, ((0, 0), (1, 1)): rest / 4,
                 ((1, 1), (0, 0)): rest / 4, ((1, 1), (1, 1)): rest / 4}
        iv = iv_model()
        q = {}
        for t in iv.types:
            p = F(1, 2) * joint.get((iv.fl[1][t[1]], iv.fl[2][t[2]]), F(0))
            if p:
                q[t] = p
        obs = obs_from_q(iv, q)
        lo, hi = iv.bounds(obs, ate(iv), exog_root="Z")
        print(f"  complier {s}: true ATE {query_value(iv, q, ate(iv))}, "
              f"Z-exog ATE bounds [{lo}, {hi}] width {hi - lo}")


def table5_mec_census():
    print("== 5. Markov equivalence census (no latent variables) ==")
    for n in (2, 3, 4):
        classes = mec_census(n)
        sizes = sorted(len(v) for v in classes.values())
        singletons = sum(1 for s in sizes if s == 1)
        print(f"  n={n}: {sum(sizes)} DAGs, {len(classes)} MECs, "
              f"{singletons} singleton classes, largest class {max(sizes)}")


def table6_mec_disagreement():
    print("== 6. One observational distribution, one MEC, three answers ==")
    obs = {}
    for x in (0, 1):
        for y in (0, 1):
            for z in (0, 1):
                obs[(x, y, z)] = (F(1, 2) * (F(4, 5) if y == x else F(1, 5))
                                  * (F(9, 10) if z == y else F(1, 10)))
    shapes = [("chain X->Y->Z", frozenset({(0, 1), (1, 2)}),
               ["X", "Y", "Z"], {"X": [], "Y": ["X"], "Z": ["Y"]}),
              ("fork  X<-Y->Z", frozenset({(1, 0), (1, 2)}),
               ["Y", "X", "Z"], {"Y": [], "X": ["Y"], "Z": ["Y"]}),
              ("rev   X<-Y<-Z", frozenset({(2, 1), (1, 0)}),
               ["Z", "Y", "X"], {"Z": [], "Y": ["Z"], "X": ["Y"]})]
    for name, edges, order, parents in shapes:
        m = Model(order, parents)
        obs_m = {tuple(dict(zip(["X", "Y", "Z"], cell))[n] for n in order): p
                 for cell, p in obs.items()}
        cf = m.bounds(obs_m, lambda t, m=m: m.evaluate(t, {"X": 1})["Z"])
        print(f"  {name}: P(Z=1|do X=1) no-latent "
              f"{do_probability(3, edges, obs, {0: 1}, 2)}, "
              f"arbitrary-q cf bounds {fmt(cf)}")


def table7_positivity():
    print("== 7. PN: weak association widens bounds, rare evidence does not ==")
    xy = xy_model()

    def pn(obs, exog=None):
        return xy.conditional_bounds(
            obs, {"X": 1, "Y": 1},
            lambda t: int(xy.evaluate(t, {"X": 0})["Y"] == 0),
            exog_root=exog)

    for t in (F(2, 5), F(3, 10), F(13, 50), F(1, 4)):
        obs = {(0, 0): t, (0, 1): F(1, 2) - t,
               (1, 0): F(1, 2) - t, (1, 1): t}
        print(f"  P(X=Y)={2*t}: PN arbitrary {fmt(pn(obs))}, "
              f"X-exog {fmt(pn(obs, 'X'))}")
    for eps in (F(1, 2), F(1, 10), F(1, 100)):
        obs = {(1, 1): eps * F(4, 5), (1, 0): eps * F(1, 5),
               (0, 1): (1 - eps) * F(2, 5), (0, 0): (1 - eps) * F(3, 5)}
        print(f"  P(X=1)={eps} (conditionals fixed): PN X-exog "
              f"{fmt(pn(obs, 'X'))}")
    obs = {(0, 0): F(1, 2), (1, 1): F(1, 2)}
    try:
        xy.conditional_bounds(obs, {"X": 1, "Y": 0}, lambda t: 1)
    except ValueError as e:
        print(f"  zero-probability evidence: {e}")


def table8_frontdoor():
    print("== 8. Front-door shape X->M->Y with latent X-Y confounding ==")
    fd = frontdoor_model()
    pxfy = {(0,): {(0, 0): F(3, 10), (0, 1): F(2, 10)},
            (1,): {(0, 1): F(2, 10), (1, 1): F(3, 10)}}
    pm = {(0, 0): F(1, 10), (0, 1): F(7, 10), (1, 1): F(2, 10)}
    q = {}
    for t in fd.types:
        p = (pxfy.get(fd.fl[0][t[0]], {}).get(fd.fl[2][t[2]], F(0))
             * pm.get(fd.fl[1][t[1]], F(0)))
        if p:
            q[t] = p
    obs = obs_from_q(fd, q)

    def prob(ev):
        return sum(p for c, p in obs.items()
                   if all(c[fd.nodes.index(n)] == v for n, v in ev.items()))

    def fd_formula(x):
        tot = F(0)
        for m in (0, 1):
            inner = sum(prob({"X": xp, "M": m, "Y": 1})
                        / prob({"X": xp, "M": m}) * prob({"X": xp})
                        for xp in (0, 1))
            tot += prob({"X": x, "M": m}) / prob({"X": x}) * inner
        return tot

    print(f"  true ATE {query_value(fd, q, ate(fd))}, "
          f"front-door formula {fd_formula(1) - fd_formula(0)}")
    print(f"  arbitrary-q ATE bounds {fmt(fd.bounds(obs, ate(fd)))}"
          "  (shape alone does not identify)")
    try:
        fd.bounds(obs, ate(fd), exog_root="X")
        print("  X-exogeneity: compatible")
    except Infeasible:
        print("  X-exogeneity: FALSIFIED by the observational distribution "
              "(LP infeasible)")


if __name__ == "__main__":
    table1_regimes()
    table2_census()
    table3_iv()
    table4_iv_strength()
    table5_mec_census()
    table6_mec_disagreement()
    table7_positivity()
    table8_frontdoor()
