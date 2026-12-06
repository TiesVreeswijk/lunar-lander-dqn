# Theory note: from Q-learning to DQN

*Sprint 1 · LunarLander DQN project*

## 1. The reinforcement learning loop

An **agent** interacts with an **environment** in discrete time steps. At step *t* it observes a
**state** $s_t$, picks an **action** $a_t$, and receives a **reward** $r_{t+1}$ and the next state
$s_{t+1}$. Nobody tells the agent the correct action. It only sees the reward, and it has to work
out which actions lead to high reward later on. The agent's behaviour is its **policy**
$\pi(a \mid s)$: the rule that chooses an action in each state.

In LunarLander the state is 8 numbers: x/y position, x/y velocity, angle, angular velocity, and
two leg-contact flags. There are 4 actions: do nothing, left engine, main engine, right engine.
The reward:
- rises as the lander gets closer to the pad, slower and more level;
- gives +10 per leg on the ground, +100 for coming to rest and −100 for crashing;
- takes a small amount off for each frame an engine fires.

An episode with a score of 200 or more counts as a successful landing.

## 2. Markov decision process and return

Formally this is a **Markov decision process (MDP)** $(S, A, P, R, \gamma)$. The Markov property
says that the next state depends only on the current state and action, not on the history before
it. The goal is to maximise the **return**, the discounted sum of future rewards:

$$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}$$

The **discount factor** $\gamma \in [0,1)$ makes near rewards count more than distant ones and
keeps the sum finite. With $\gamma = 0.99$ a reward 100 steps ahead still counts for about 37%,
which matters here: the +100 for landing only comes at the end of a long episode.

## 3. Action values and the Bellman equation

The **action-value function** $Q^\pi(s,a)$ is the expected return from taking action *a* in state
*s* and following $\pi$ afterwards. The optimal $Q^*$ satisfies the **Bellman optimality equation**:

$$Q^*(s,a) = \mathbb{E}\left[\, r + \gamma \max_{a'} Q^*(s', a') \;\middle|\; s, a \right]$$

In words: the value of an action is the immediate reward plus the discounted value of the best
action in the next state. Once $Q^*$ is known, the optimal policy is simply to act greedily:
$\pi^*(s) = \arg\max_a Q^*(s,a)$.

## 4. Q-learning

**Q-learning** learns $Q^*$ from experience without a model of the environment. After each
transition $(s, a, r, s')$ it nudges its estimate towards the Bellman target:

$$Q(s,a) \leftarrow Q(s,a) + \alpha \big[\underbrace{r + \gamma \max_{a'} Q(s',a')}_{\text{target}} - Q(s,a)\big]$$

where $\alpha$ is the learning rate. The term in brackets is the **TD error**. Q-learning is
*off-policy*: it learns about the greedy policy while behaving differently. To keep discovering
better actions, the agent explores with **ε-greedy**: a random action with probability ε,
otherwise the best known action. ε starts at 1 and decays towards 0.01 during training.

## 5. Deep Q-Network (DQN)

A table of Q-values is impossible here, because the state is continuous. **DQN** (Mnih et al.,
2015) replaces the table with a neural network $Q(s, a; \theta)$ that outputs 4 Q-values for an
input of 8 numbers. It is trained by minimising the squared TD error on a mini-batch (in practice
often the Huber loss):

$$L(\theta) = \big( r + \gamma (1 - \text{done}) \max_{a'} Q(s', a'; \theta^-) - Q(s, a; \theta) \big)^2$$

Naively combining a neural network with Q-learning is unstable. DQN adds two fixes:

- **Experience replay.** Transitions are stored in a large buffer, and training uses random
  mini-batches from it. This breaks the strong correlation between consecutive steps and reuses
  each experience many times.
- **Target network.** The target is computed with a separate copy of the network, with weights
  $\theta^-$ that are only synced every N steps. Otherwise the target would shift with every
  update, and the network would end up chasing its own predictions.

The `(1 − done)` factor stops the agent from bootstrapping past the end of an episode. I also use
gradient clipping and save the best checkpoint as further protection against the
"rise-then-collapse" behaviour named in the project risks.

## 6. Baseline

A random policy scores **−205.9 ± 118.6** over the fixed 100-episode test (seeds 1000–1099).
It crashes within about 96 steps on average. The DQN has to close a gap of roughly 400 points to
reach the solved score of 200.

**Sources:** Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.), ch. 3 and 6;
Mnih et al., "Human-level control through deep reinforcement learning", *Nature* 518 (2015);
Gymnasium LunarLander-v3 documentation.
