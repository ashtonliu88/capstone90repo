"""Small invariants independent of the reported pilot averages."""
import unittest

import torch

from baseline import HORIZON, Simulator, make_scenario, request_policy, run


class SimulatorChecks(unittest.TestCase):
    def test_order_arrives_after_four_periods(self):
        scenario = make_scenario("one_store_lost", "discovery")
        data = {k: v[:1].clone() for k, v in scenario.get_data().items()}
        data["demands"].zero_()
        data["initial_inventories"].zero_()
        sim = Simulator(device="cpu")
        observation, _ = sim.reset(5, scenario.problem_params, data, scenario.observation_params)
        for t in range(5):
            self.assertEqual(observation["store_inventories"][0, 0, 0].item(), 7 if t == 4 else 0)
            observation, _, _, _, _ = sim.step({"stores": torch.tensor([[[7. if t == 0 else 0.]]])})

    def test_fallback_is_inactive_without_loss_of_messages(self):
        scenario = make_scenario("one_warehouse_lost_demand", "discovery")
        data = scenario.get_data()
        zero, _ = run(scenario, data, request_policy(scenario, None, False, 0))
        mean, _ = run(scenario, data, request_policy(scenario, None, True, 0))
        torch.testing.assert_close(zero, mean, rtol=0, atol=0)

    def test_actions_do_not_see_future_demand(self):
        scenario = make_scenario("one_warehouse_lost_demand", "discovery")
        data = scenario.get_data()
        alt = dict(data, demands=data["demands"].clone())
        alt["demands"][:, :, 3:] += 100
        policy = request_policy(scenario, None, False, 0)
        def prefix(batch):
            sim = Simulator(device="cpu")
            obs, _ = sim.reset(HORIZON, scenario.problem_params, batch, scenario.observation_params)
            actions = []
            for t in range(4):
                action = policy(obs, t)
                actions.append(action)
                obs, _, _, _, _ = sim.step(action)
            return actions
        torch.testing.assert_close(prefix(data), prefix(alt), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
