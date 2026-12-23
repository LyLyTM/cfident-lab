import unittest
from fractions import Fraction as F

from cfident.core import (
    Infeasible, Model, all_dags, do_probability, frontdoor_model,
    iv_model, lp_max, lp_max_certified, lp_max_vertex_oracle, mec_census,
    mec_key, obs_from_q, query_value, verify_certificate, xy_model,
)

OBS_XY = {(0, 0): F(3, 10), (0, 1): F(1, 5), (1, 0): F(1, 10),
          (1, 1): F(2, 5)}


def ate(m):
    return lambda t: m.evaluate(t, {"X": 1})["Y"] - m.evaluate(t, {"X": 0})["Y"]


def pns(m):
    return lambda t: int(m.evaluate(t, {"X": 1})["Y"] == 1
                         and m.evaluate(t, {"X": 0})["Y"] == 0)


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


class TestLP(unittest.TestCase):
    def test_simplex_matches_vertex_oracle_on_grid(self):
        xy = xy_model()
        for D in (4, 6):
            for a in range(D + 1):
                for b in range(D + 1 - a):
                    for c_ in range(D + 1 - a - b):
                        d = D - a - b - c_
                        obs = {(0, 0): F(a, D), (0, 1): F(b, D),
                               (1, 0): F(c_, D), (1, 1): F(d, D)}
                        A, rhs = xy.constraints(obs)
                        cvec = [F(ate(xy)(t)) for t in xy.types]
                        self.assertEqual(lp_max(cvec, A, rhs)[0],
                                         lp_max_vertex_oracle(cvec, A, rhs))

    def test_dual_certificate_verifies_and_tamper_rejected(self):
        xy = xy_model()
        A, rhs = xy.constraints(OBS_XY)
        cvec = [F(ate(xy)(t)) for t in xy.types]
        value, _x, y = lp_max_certified(cvec, A, rhs)
        self.assertTrue(verify_certificate(cvec, A, rhs, value, y))
        y_bad = y[:]
        y_bad[0] += 1
        self.assertFalse(verify_certificate(cvec, A, rhs, value, y_bad))
        self.assertFalse(verify_certificate(cvec, A, rhs, value + 1, y))

    def test_infeasible_detected(self):
        # Monotonicity + exogeneity contradicts P(Y=1|X=0)=1, P(Y=1|X=1)=0.
        xym = xy_model(monotone=True)
        obs = {(0, 1): F(1, 2), (1, 0): F(1, 2)}
        with self.assertRaises(Infeasible):
            xym.bounds(obs, ate(xym), exog_root="X")


class TestXY(unittest.TestCase):
    def test_type_counts(self):
        self.assertEqual(len(xy_model().types), 8)
        self.assertEqual(len(xy_model(monotone=True).types), 6)
        self.assertEqual(len(iv_model().types), 32)
        self.assertEqual(len(frontdoor_model().types), 32)

    def test_arbitrary_confounding_bounds(self):
        xy = xy_model()
        self.assertEqual(xy.bounds(OBS_XY, ate(xy)), (F(-3, 10), F(7, 10)))
        self.assertEqual(xy.bounds(OBS_XY, pns(xy)), (F(0), F(7, 10)))

    def test_ate_width_always_one_on_grid(self):
        xy = xy_model()
        D = 8
        for a in range(D + 1):
            for b in range(D + 1 - a):
                for c_ in range(D + 1 - a - b):
                    d = D - a - b - c_
                    obs = {(0, 0): F(a, D), (0, 1): F(b, D),
                           (1, 0): F(c_, D), (1, 1): F(d, D)}
                    lo, hi = xy.bounds(obs, ate(xy))
                    self.assertEqual(hi - lo, 1)

    def test_monotonicity_only_cuts_one_side(self):
        xym = xy_model(monotone=True)
        self.assertEqual(xym.bounds(OBS_XY, ate(xym)), (F(0), F(7, 10)))

    def test_exogeneity_point_identifies_ate_not_pns(self):
        xy = xy_model()
        self.assertEqual(xy.bounds(OBS_XY, ate(xy), exog_root="X"),
                         (F(2, 5), F(2, 5)))
        self.assertEqual(xy.bounds(OBS_XY, pns(xy), exog_root="X"),
                         (F(2, 5), F(3, 5)))

    def test_monotone_plus_exog_point_identifies_pns(self):
        xym = xy_model(monotone=True)
        self.assertEqual(xym.bounds(OBS_XY, pns(xym), exog_root="X"),
                         (F(2, 5), F(2, 5)))

    def test_conditional_pn_ps(self):
        xy = xy_model()
        pn = xy.conditional_bounds(
            OBS_XY, {"X": 1, "Y": 1},
            lambda t: int(xy.evaluate(t, {"X": 0})["Y"] == 0))
        ps = xy.conditional_bounds(
            OBS_XY, {"X": 0, "Y": 0},
            lambda t: int(xy.evaluate(t, {"X": 1})["Y"] == 1))
        self.assertEqual(pn, (F(0), F(1)))
        self.assertEqual(ps, (F(0), F(1)))
        pn_exog = xy.conditional_bounds(
            OBS_XY, {"X": 1, "Y": 1},
            lambda t: int(xy.evaluate(t, {"X": 0})["Y"] == 0),
            exog_root="X")
        self.assertEqual(pn_exog, (F(1, 2), F(3, 4)))

    def test_zero_evidence_raises(self):
        xy = xy_model()
        obs = {(0, 0): F(1, 2), (1, 1): F(1, 2)}
        with self.assertRaises(ValueError):
            xy.conditional_bounds(obs, {"X": 1, "Y": 0}, lambda t: 1)

    def test_joint_counterfactual_identities(self):
        xy = xy_model()
        # P(Y1=1,Y0=1) + PNS = P(Y1=1): bound intervals must be consistent
        # with a common value; here check the exact bound endpoints.
        both1 = lambda t: int(xy.evaluate(t, {"X": 1})["Y"] == 1
                              and xy.evaluate(t, {"X": 0})["Y"] == 1)
        self.assertEqual(xy.bounds(OBS_XY, both1), (F(0), F(3, 5)))
        self.assertEqual(xy.bounds(OBS_XY, both1, exog_root="X"),
                         (F(1, 5), F(2, 5)))


class TestIV(unittest.TestCase):
    def test_bounds_contain_truth_and_shrink(self):
        iv, q, obs = iv_truth()
        self.assertEqual(query_value(iv, q, ate(iv)), F(3, 10))
        arb = iv.bounds(obs, ate(iv))
        exog = iv.bounds(obs, ate(iv), exog_root="Z")
        mono = iv_model(monotone=True)
        mono_b = mono.bounds(obs, ate(mono), exog_root="Z")
        self.assertEqual(arb, (F(-3, 10), F(7, 10)))
        self.assertEqual(exog, (F(-1, 10), F(3, 5)))
        self.assertEqual(mono_b, (F(1, 10), F(3, 5)))
        for lo, hi in (arb, exog, mono_b):
            self.assertLessEqual(lo, F(3, 10))
            self.assertLessEqual(F(3, 10), hi)

    def test_complier_effect_point_identified_wald(self):
        _iv, _q, obs = iv_truth()
        mono = iv_model(monotone=True)
        share = mono.bounds(obs, lambda t: int(mono.fl[1][t[1]] == (0, 1)),
                            exog_root="Z")
        numer = mono.bounds(
            obs,
            lambda t: (mono.evaluate(t, {"X": 1})["Y"]
                       - mono.evaluate(t, {"X": 0})["Y"])
            if mono.fl[1][t[1]] == (0, 1) else 0,
            exog_root="Z")
        self.assertEqual(share, (F(3, 10), F(3, 10)))
        self.assertEqual(numer, (F(1, 10), F(1, 10)))
        self.assertEqual(numer[0] / share[0], F(1, 3))  # Wald ratio

    def test_nested_counterfactual(self):
        iv, _q, obs = iv_truth()
        nested = lambda t: iv.evaluate(
            t, {"X": iv.evaluate(t, {"Z": 1})["X"]})["Y"]
        self.assertEqual(iv.bounds(obs, nested), (F(3, 10), F(4, 5)))
        # With Z exogenous it collapses to P(Y=1 | Z=1) = 3/5.
        self.assertEqual(iv.bounds(obs, nested, exog_root="Z"),
                         (F(3, 5), F(3, 5)))


class TestFrontdoor(unittest.TestCase):
    def _setup(self):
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
        return fd, q, obs_from_q(fd, q)

    def test_arbitrary_q_bounds_wide_formula_inside(self):
        fd, q, obs = self._setup()
        self.assertEqual(query_value(fd, q, ate(fd)), F(7, 25))
        self.assertEqual(fd.bounds(obs, ate(fd)), (F(-3, 50), F(47, 50)))

    def test_x_exogeneity_falsified_by_obs(self):
        fd, _q, obs = self._setup()
        with self.assertRaises(Infeasible):
            fd.bounds(obs, ate(fd), exog_root="X")


class TestMEC(unittest.TestCase):
    def test_census_counts(self):
        self.assertEqual(len(all_dags(3)), 25)
        self.assertEqual(len(all_dags(4)), 543)
        c3 = mec_census(3)
        self.assertEqual(len(c3), 11)
        self.assertEqual(sorted(len(v) for v in c3.values()),
                         [1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 6])
        c4 = mec_census(4)
        self.assertEqual(len(c4), 185)
        self.assertEqual(max(len(v) for v in c4.values()), 24)

    def test_chain_fork_rev_same_mec_collider_differs(self):
        chain = frozenset({(0, 1), (1, 2)})
        fork = frozenset({(1, 0), (1, 2)})
        rev = frozenset({(2, 1), (1, 0)})
        coll = frozenset({(0, 1), (2, 1)})
        self.assertEqual(mec_key(3, chain), mec_key(3, fork))
        self.assertEqual(mec_key(3, chain), mec_key(3, rev))
        self.assertNotEqual(mec_key(3, chain), mec_key(3, coll))

    def test_same_obs_different_do_within_mec(self):
        obs = {}
        for x in (0, 1):
            for y in (0, 1):
                for z in (0, 1):
                    obs[(x, y, z)] = (F(1, 2)
                                      * (F(4, 5) if y == x else F(1, 5))
                                      * (F(9, 10) if z == y else F(1, 10)))
        chain = frozenset({(0, 1), (1, 2)})
        fork = frozenset({(1, 0), (1, 2)})
        rev = frozenset({(2, 1), (1, 0)})
        self.assertEqual(do_probability(3, chain, obs, {0: 1}, 2), F(37, 50))
        self.assertEqual(do_probability(3, fork, obs, {0: 1}, 2), F(1, 2))
        self.assertEqual(do_probability(3, rev, obs, {0: 1}, 2), F(1, 2))

    def test_cf_bounds_per_dag_in_mec(self):
        # Arbitrary latent confounding (arbitrary q) on top of each DAG
        # shape in the chain MEC, same observational distribution.
        obs_xyz = {}
        for x in (0, 1):
            for y in (0, 1):
                for z in (0, 1):
                    obs_xyz[(x, y, z)] = (F(1, 2)
                                          * (F(4, 5) if y == x else F(1, 5))
                                          * (F(9, 10) if z == y else F(1, 10)))
        shapes = [
            (["X", "Y", "Z"], {"X": [], "Y": ["X"], "Z": ["Y"]}),
            (["Y", "X", "Z"], {"Y": [], "X": ["Y"], "Z": ["Y"]}),
            (["Z", "Y", "X"], {"Z": [], "Y": ["Z"], "X": ["Y"]}),
        ]
        results = []
        for order, parents in shapes:
            m = Model(order, parents)
            obs = {tuple(dict(zip(["X", "Y", "Z"], cell))[n] for n in order): p
                   for cell, p in obs_xyz.items()}
            results.append(m.bounds(
                obs, lambda t, m=m: m.evaluate(t, {"X": 1})["Z"]))
        self.assertEqual(results[0], (F(37, 100), F(87, 100)))
        self.assertEqual(results[1], (F(1, 2), F(1, 2)))
        self.assertEqual(results[2], (F(1, 2), F(1, 2)))


if __name__ == "__main__":
    unittest.main()
