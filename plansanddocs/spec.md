1. #8 — Adversarial Disaster Discovery

Highest novelty potential · High technical depth · Moderate-to-high implementation risk



Refined research question: Can an adversarial scenario-generation system discover realistic supply-chain disruptions that cause previously reliable multi-agent coordination policies to fail, and can those discoveries systematically improve robustness?



This is my favorite because it changes the research problem from how agents respond to disasters to how we discover disasters that exploit the agents' decision-making weaknesses.

Why existing literature leaves room

The 2026 paper A Symbiotic Generative Adversarial Network Framework for Supply Chain Stress-Testing already generates novel disruption scenarios with a conditional GAN. Its experiments report 60.5% greater simulated cascading failure impact compared with the known-unknown scenarios used for training. 

Taylor & Francis Online





However, its emphasis is on generating disruptions to a supply-chain network, not explicitly searching for weaknesses in a particular LLM-agent coordination policy.



Potential original contribution: Develop a policy-aware adversarial stress-testing framework that searches for realistic disruption sequences specifically because they trigger harmful interactions among autonomous agents.



You could build a system that:

- Learns to generate combinations of supplier outages, delayed updates, communication partitions, and demand spikes.

- Searches for situations in which locally reasonable agent decisions collectively produce severe shortages.

- Identifies recurring failure mechanisms and tests whether agents become more robust after training or adapting to those scenarios.

- Evaluates whether discovered failures transfer to unseen agent policies and network configurations.

The main metrics would be worst-case shortage cost, disruption severity under a fixed shock budget, failure diversity, search efficiency, and robustness improvement on held-out scenarios.



Why I'd choose it: It could yield both a new benchmark and an algorithmic method, rather than simply evaluating another multi-agent architecture. The key risk is preventing the adversarial generator from finding unrealistic or trivial failure scenarios.
