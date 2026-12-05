# Environments

Each page below describes one environment in the layout used by
[Gymnasium](https://gymnasium.farama.org/environments/mujoco/) and
[MO-Gymnasium](https://mo-gymnasium.farama.org/): action space, observation space,
reward terms, starting state and episode end.

| Environment | Robot | Action | Policy obs | Critic obs | Config |
| --- | --- | --- | --- | --- | --- |
| [`MOGo2`](go2.md) | Unitree Go2 quadruped | `Box(-1, 1, (12,))` | `(225,)` | `(271,)` | `config/go2.yaml` |
| [`MOG1`](g1.md) | Unitree G1 humanoid | `Box(-1, 1, (29,))` | `(480,)` | `(506,)` | `config/g1.yaml` |

Observation sizes assume `history_length: 5`.

## Shared conventions

- **Selecting an environment.** Set `env:` in the YAML config to the class name
  (`MOGo2`, `MOG1`); [`create_environment`][moplayground.envs.create.create_environment]
  builds it.
- **Observations** are a dict with two keys. `state` holds only signals the real robot
  can measure, with sensor noise, and is the policy input. `privileged_state` appends
  clean, sim-only quantities; the critic reads it when the network params set
  `value_obs_key: privileged_state`.
- **Rewards** are vectors with one entry per objective. The environment computes a
  dict of named, unweighted reward terms; the config weights them and groups them into
  objectives (see
  [How the reward vector is formed](../guides/environment.md#how-the-reward-vector-is-formed)).
  Weights and objectives live in the config file and are not listed on these pages.
- **Backends.** Both environments run on `jnp` (MJX, for training) and `np` (MuJoCo C
  bindings, for rollouts).
