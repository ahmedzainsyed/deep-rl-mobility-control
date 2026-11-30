# Research and implementation references

These references informed the algorithm and model design. The simulator parameters are generic assumptions; no external dataset or Yamaha vehicle specification was used to calibrate the model.

1. **van Hasselt, H., Guez, A., & Silver, D. (2016).** “Deep Reinforcement Learning with Double Q-Learning.” *Proceedings of the AAAI Conference on Artificial Intelligence*, 30(1), 2094–2100. [DOI: 10.1609/aaai.v30i1.10295](https://doi.org/10.1609/aaai.v30i1.10295). The paper motivates separating next-action selection from target-value evaluation to mitigate overestimation in DQN.
2. **PyTorch Tutorials.** [Reinforcement Learning (DQN) Tutorial](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html). Used as an implementation reference for replay memory, a target network, epsilon-greedy exploration, Huber loss and neural-network action-value estimation.
3. **Farama Foundation.** [Gymnasium environment API](https://gymnasium.farama.org/v1.0.0/api/env/) and [custom environment creation tutorial](https://gymnasium.farama.org/main/tutorials/gymnasium_basics/environment_creation/). The environment follows the seeded `reset()` and five-value `step()` interface, distinguishing `terminated` from `truncated`.
4. **Cid Fernández, D. (2016).** *Model Building and Energy Efficient Control of a Series-Parallel Plug-in Hybrid Electric Vehicle.* Chalmers University of Technology. [Thesis PDF](https://publications.lib.chalmers.se/records/fulltext/238798/238798.pdf). Used as a reference for longitudinal force balance, aerodynamic drag, rolling resistance and road-grade force components.
5. **Köpf, F., Puccetti, L., Rathgeber, C., & Hohmann, S. (2020).** “Reinforcement Learning for Speed Control with Feedforward to Track Velocity Profiles in a Real Vehicle.” *23rd IEEE International Conference on Intelligent Transportation Systems*. [DOI: 10.1109/ITSC45102.2020.9294541](https://doi.org/10.1109/ITSC45102.2020.9294541). This real-vehicle study illustrates the additional challenges that arise when applying RL speed control to real longitudinal dynamics and changing velocity profiles. It is not evidence that this repository's simulator is vehicle-ready.
6. **Liu, Y., et al. (2024).** “Distributed Drive Autonomous Vehicle Trajectory Tracking Control Based on Multi-Agent Deep Reinforcement Learning.” *Mathematics*, 12(11), 1614. [DOI: 10.3390/math12111614](https://doi.org/10.3390/math12111614). This study uses DDPG for longitudinal velocity control and DQN for a discrete lateral-control action, illustrating why a discrete DQN action set is a modelling choice rather than the universal best method for continuous vehicle actuation.

## What the references do not establish

- They do not validate this repository's illustrative vehicle parameters.
- They do not certify the reward weights as comfort or safety objectives.
- They do not support claims of physical-vehicle performance, energy savings, regeneration, safety or deployment readiness for this project.
