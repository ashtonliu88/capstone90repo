"""Invariants that the reported results rely on. Run: python tests/test_gan_research.py"""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ganstress import data, gan, realism, repair, search  # noqa: E402
from ganstress.replay import Policy, make_bank, nothing, rollout  # noqa: E402

torch.set_num_threads(1)


class Replay(unittest.TestCase):
    def test_reproduces_the_published_pilot(self):
        """experiments/results/timing.csv, evaluation split, skip rule, offset +1."""
        bank, sc = make_bank(1024, 20000), nothing(1, 5)
        sc.demand[0, 0, 48:50] += 5
        sc.drop[0, 0, 49:51] = True
        arms = [rollout(bank, Policy(), sc.only(d, m), capacity_mult=float("inf"))[0][0, :, 1].mean().item()
                for d, m in ((False, False), (True, False), (False, True), (True, True))]
        for got, want in zip(arms, (201.69336, 269.36097, 236.15274, 334.34799)):
            self.assertAlmostEqual(got, want, places=2)
        self.assertAlmostEqual(arms[3] - arms[1] - arms[2] + arms[0], 30.52763, places=2)

    def test_delayed_supply_is_conserved_and_hurts(self):
        """rollout(check=True) asserts unit balance including the supplier queue."""
        bank, sc = make_bank(64, 10000), nothing(2, 5)
        sc.loss[1, 48:52] = 1.0
        cost = rollout(bank, Policy(), sc, check=True)[0][:, :, 1].mean(1)
        self.assertGreater(cost[1], cost[0])

    def test_policy_cannot_see_the_future(self):
        bank, sc = make_bank(16, 10000), nothing(2, 5)
        sc.demand[1, :, 60:] += 50
        trace = rollout(bank, Policy(), sc, record=True)[1]
        torch.testing.assert_close(trace[0, :60, :, 2], trace[1, :60, :, 2])      # dispatches
        self.assertFalse(torch.allclose(trace[0, 60:, :, 2], trace[1, 60:, :, 2]))


class Model(unittest.TestCase):
    def test_generator_output_is_feasible_by_construction(self):
        torch.manual_seed(0)
        n, d = 200, torch.randint(3, data.T + 1, (200,))
        c = gan.condition(torch.randint(0, 3, (n,)), torch.rand(n) * 4, d, torch.tensor([[1., 2.]] * 3))
        x = gan.Generator()(torch.randn(n, gan.Z_DIM) * 3, c)
        self.assertTrue((x >= 0).all())
        torch.testing.assert_close(x.sum(1), torch.ones(n))
        self.assertEqual((x * (1 - gan.mask_of(d))).abs().max().item(), 0)

    def test_gradient_penalty_matches_a_known_gradient(self):
        """For a linear critic w.x the norm is |w| over the active cells only."""
        w = torch.arange(1., data.T + 1)
        c = gan.condition(torch.zeros(4, dtype=torch.long), torch.ones(4), torch.full((4,), 5),
                          torch.tensor([[1., 2.]] * 3))
        gp, norm = gan.gradient_penalty(lambda x, c: (x[:, 0] * w).sum(1), torch.rand(4, 1, data.T),
                                        torch.rand(4, 1, data.T), c, torch.Generator())
        want = w[:5].norm()
        torch.testing.assert_close(norm.detach(), want)
        torch.testing.assert_close(gp.detach(), (want - 1) ** 2)

    def test_realism_checks_separate_same_from_different(self):
        g = torch.Generator().manual_seed(0)
        a, b = torch.randn(80, 5, generator=g), torch.randn(80, 5, generator=g)
        self.assertGreater(realism.mmd_test(a, b, g)[1], 0.05)
        self.assertLess(realism.mmd_test(a, b + 1.5, g)[1], 0.01)
        self.assertGreater(realism.copying(a + 1e-4, b, a), 0.99)                 # memorised


class Search(unittest.TestCase):
    def setUp(self):
        self.train = data.load().part("train")
        self.bank = make_bank(16, 10000)

    def test_projection_hits_budget_and_cap(self):
        d = torch.randint(3, data.T + 1, (300,))
        x = search.Free()(torch.randn(300, data.T) * 3, 0, None, d)
        y = search.project(x, 10.0, 5.0)
        torch.testing.assert_close(y.sum(1), torch.full((300,), 10.0), atol=1e-3, rtol=0)
        self.assertLessEqual(y.max().item(), 5.0 + 1e-4)
        self.assertEqual((y * (1 - gan.mask_of(d))).abs().max().item(), 0)

    def test_every_method_gets_equal_shocks_and_respects_the_budget(self):
        for task in search.TASKS:
            for source in (search.Free(), search.Parametric(), search.Resample(self.train)):
                space = search.Space(task, source, self.train, self.bank.mu)
                sc = space.build(space.sample(50, torch.Generator().manual_seed(1)))
                units = 10.0 if 0 in space.kinds else 0.0
                loss = 2.0 if 2 in space.kinds else 0.0
                torch.testing.assert_close(sc.demand.sum((1, 2)), torch.full((50,), units), atol=1e-3, rtol=0)
                torch.testing.assert_close(sc.loss.sum(1), torch.full((50,), loss), atol=1e-3, rtol=0)
                self.assertTrue((sc.drop.sum((1, 2)) == search.DROP_LEN).all())
                self.assertLessEqual(sc.loss.max().item(), 1.0 + 1e-4)
            for method in (search.random_search, search.cem, search.surrogate_search):
                ev = search.Evaluator(space, self.bank, budget=4000)
                g, s = method(space, ev, torch.Generator().manual_seed(0), pop=20)
                self.assertLessEqual(ev.used, 4000)
                self.assertEqual(len(g.u), len(s))

    def test_cached_message_arms_do_not_change_scores(self):
        space = search.Space("surge", search.Free(), self.train, self.bank.mu)
        g = space.sample(30, torch.Generator().manual_seed(2))
        warm = search.Evaluator(space, self.bank)
        warm(g)
        torch.testing.assert_close(warm(g), search.Evaluator(space, self.bank)(g))


class Repair(unittest.TestCase):
    def test_tuned_policy_is_interior_and_repair_respects_the_cost_limit(self):
        bank = make_bank(32, 60000)
        start = repair.choose(bank)
        for name in ("z_store", "z_wh"):
            self.assertNotIn(getattr(start, name), (repair.GRID[name][0], repair.GRID[name][-1]))
        lost = nothing(1, 5)
        lost.demand[0, 0, 48:50], lost.drop[0, 0, 49:51] = 5, True
        fixed = repair.choose(bank, lost, start)
        cost = lambda p, sc: rollout(bank, p, sc)[0][:, :, 0].mean().item()
        self.assertGreater(fixed.fallback, 0)
        self.assertLess(cost(fixed, lost), cost(start, lost))
        self.assertLessEqual(cost(fixed, nothing(1, 5)), 1.0201 * cost(start, nothing(1, 5)))


class Data(unittest.TestCase):
    def test_frozen_event_counts_and_leakage(self):
        p = data.load()
        demand = p.type.numpy() < 2
        counts = {s: int((demand & (p.split == s)).sum()) for s in ("train", "val", "test_time", "test_store")}
        self.assertEqual(counts, dict(train=122, val=32, test_time=94, test_store=24))
        groups = {s: set(p.group[p.split == s]) for s in ("train", "val", "test_time", "test_store")}
        for other in ("val", "test_time", "test_store"):
            self.assertFalse(groups["train"] & groups[other])       # no shared week or storm
        torch.testing.assert_close(p.shape.sum(1), torch.ones(len(p)))


if __name__ == "__main__":
    unittest.main()
