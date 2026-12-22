# Unitree Go2

| Property | Value |
| --- | --- |
| Environment | [`MOGo2`][moplayground.envs.locomotion.go2.env.MOGo2] (`env: MOGo2`) |
| Config | [`config/go2.yaml`](https://github.com/dynamicmobility/moplayground/blob/main/config/go2.yaml) |
| Action space | `Box(-1, 1, (12,), float32)` |
| Observation space | `Dict(state: Box(-inf, inf, (225,)), privileged_state: Box(-inf, inf, (271,)))` |
| Reward space | `Box(0, inf, (n_objectives,))` |
| Control rate | `1 / ctrl_dt` (50 Hz in [`config/go2.yaml`](https://github.com/dynamicmobility/moplayground/blob/main/config/go2.yaml)) |
| Model | [`src/moplayground/envs/locomotion/go2/model/scene_mjx.xml`](https://github.com/dynamicmobility/moplayground/blob/main/src/moplayground/envs/locomotion/go2/model/scene_mjx.xml) (MuJoCo Menagerie, MJX variant) |

## Description

The Unitree Go2 is a 12-DoF quadruped: three joints per leg (hip abduction, thigh,
calf). It walks forward on flat ground under joint position control. The `run` term
asks it to track a target forward speed, and the `heading` term asks it to track a
target yaw rate.

## Action Space

The action is a joint position offset from the default pose. Each control step, the
motor target is

$$
q^{\text{target}} = \bar{q} + s \, a_t
$$

where $s$ is `action_scale`. The actuators track the target with a PD law: `kp = 50`,
`kd = 0.5`, torque limit ±24 N·m. Targets are clamped to each actuator's `ctrlrange`
in [`go2_mjx.xml`](https://github.com/dynamicmobility/moplayground/blob/main/src/moplayground/envs/locomotion/go2/model/go2_mjx.xml).

Actions are in actuator order (FR, FL, RR, RL), which is also the Go2's motor order.
Joint angles and velocities in the observation use the same order.

| Index | Actuator | Joint | Default (rad) | Joint range (rad) |
| --- | --- | --- | --- | --- |
| 0 | `FR_hip` | `FR_hip_joint` | 0.0 | [-1.0472, 1.0472] |
| 1 | `FR_thigh` | `FR_thigh_joint` | 0.9 | [-1.5708, 3.4907] |
| 2 | `FR_calf` | `FR_calf_joint` | -1.8 | [-2.7227, -0.83776] |
| 3 | `FL_hip` | `FL_hip_joint` | 0.0 | [-1.0472, 1.0472] |
| 4 | `FL_thigh` | `FL_thigh_joint` | 0.9 | [-1.5708, 3.4907] |
| 5 | `FL_calf` | `FL_calf_joint` | -1.8 | [-2.7227, -0.83776] |
| 6 | `RR_hip` | `RR_hip_joint` | 0.0 | [-1.0472, 1.0472] |
| 7 | `RR_thigh` | `RR_thigh_joint` | 0.9 | [-1.5708, 3.4907] |
| 8 | `RR_calf` | `RR_calf_joint` | -1.8 | [-2.7227, -0.83776] |
| 9 | `RL_hip` | `RL_hip_joint` | 0.0 | [-1.0472, 1.0472] |
| 10 | `RL_thigh` | `RL_thigh_joint` | 0.9 | [-1.5708, 3.4907] |
| 11 | `RL_calf` | `RL_calf_joint` | -1.8 | [-2.7227, -0.83776] |

## Observation Space

### `state` (policy)

Each control step the environment builds one 45-element **frame** from the rows below,
in order. `state` is the last `history_length` frames, newest first, flattened: frame
`k` (0 = current) occupies indices `[45k, 45k + 45)`. With `history_length: 5`,
`state` has 225 elements.

Noise is zero-mean uniform on `[-h, h]`, where `h` is the half-width below times
`noise_scale`.

| Observation | Size | Frame / unit | Noise half-width |
| --- | --- | --- | --- |
| Gyroscope | 3 | IMU frame, rad/s | 0.2 |
| Accelerometer | 3 | IMU frame, m/s² | 0.2 |
| Joint angles minus default pose | 12 | actuator order, rad | 0.03 |
| Joint velocities | 12 | actuator order, rad/s | 1.5 |
| Gravity direction | 3 | IMU frame, unit vector | 0.05 |
| Previous action | 12 | actuator order | none |

### `privileged_state` (critic)

`state` followed by the clean, sim-only quantities below, in order. Feet are in order
FL, FR, RL, RR.

| Observation | Size | Frame / unit |
| --- | --- | --- |
| `state` | `45 · history_length` | as above |
| Gyroscope (no noise) | 3 | IMU frame, rad/s |
| Base linear velocity | 3 | IMU frame, m/s |
| Foot linear velocities | 4 × 3 | IMU frame, m/s |
| Base position minus foot position | 4 × 3 | IMU frame, m |
| Foot air time | 4 | s |
| Foot stance time | 4 | s |
| Minimum base-to-foot distance during the current swing | 4 | m |
| Foot contact on the previous step | 4 | 0 / 1 |

## Rewards

[`reward_function`][moplayground.envs.locomotion.go2.env.MOGo2.reward_function] returns
the unweighted terms below. Every term except `feet_air_time` is non-negative. The
weights, and how terms are grouped into objectives, are set under `env_config.reward`
in [`config/go2.yaml`](https://github.com/dynamicmobility/moplayground/blob/main/config/go2.yaml) (see [The config file](../guides/configuration.md)).

| Term | Description | Role |
| --- | --- | --- |
| `run` | Walk forward at `ideal_base_vel`. | reward |
| `heading` | Turn at `ideal_yaw_rate`. | reward |
| `alive` | Constant bonus for every step the episode lasts. | reward |
| `pose` | Keep the joints near the default pose. | reward |
| `feet_air_time` | Take full steps: swings shorter than `min_air_time` lose reward, and swings past `max_air_time` earn no more. | reward |
| `done` | Avoid ending the episode early. | penalty |
| `energy` | Use little mechanical power. | penalty |
| `torque` | Use small motor torques. | penalty |
| `softness` | Land softly, without spikes in vertical ground force. | penalty |
| `vel_rate` | Change actions smoothly from step to step. | penalty |
| `accel_rate` | Avoid jerky changes in action. | penalty |
| `lin_vel_z` | Keep the base from bouncing up and down. | penalty |
| `ang_vel_xy` | Keep the base from rolling and pitching. | penalty |
| `orientation` | Keep the base level. | penalty |
| `feet_slip` | Keep planted feet from sliding. | penalty |
| `feet_clearance` | Lift swinging feet toward the body by `swing_retraction`. | penalty |
| `feet_height` | Reach full foot lift on every swing, checked when the foot lands. | penalty |
| `stance_time` | Keep stepping: a foot planted longer than `max_stance_time` is penalized. | penalty |
| `dof_pos_limits` | Stay inside the joint range scaled by `soft_joint_pos_limit_factor`. | penalty |

### Reward vector

Terms are combined into one reward per objective as described in
[Writing an environment](../guides/environment.md), then
[`step`][moplayground.envs.locomotion.go2.env.MOGo2.step] clips each component below at
0 and sets the whole vector to 0 on a step where the simulation blows up.

## Initial State

Every episode starts at the same state, standing still:

- Base at `(0, 0, 0.284)` m with identity orientation. This is the Menagerie `home`
  keyframe raised from 0.27 m so the feet rest on the floor.
- Joints at the default pose: `(hip, thigh, calf) = (0.0, 0.9, -1.8)` rad on every leg.
- Zero velocity, with the motor targets at the default pose.
- The observation history is filled with copies of the first frame, whose previous
  action is zero.

## Episode End

### Termination

The episode terminates when either:

1. The state is non-finite (`qpos` or `qvel` contains NaN or inf). The reward is 0 and
   the observation is held at its last value.
2. `termination.enabled` is true and the base height `qpos[2]` is below
   `termination.base_height`.

### Truncation

Training cuts episodes after `learning_params.ppo_params.episode_length` control steps.

## Arguments

[`MOGo2`][moplayground.envs.locomotion.go2.env.MOGo2] reads these keys from `env_config`:

| Key | Description |
| --- | --- |
| `ctrl_dt` | Control period (s) |
| `sim_dt` | Physics timestep (s) |
| `action_scale` | Scale from action to joint position offset (rad) |
| `history_length` | Number of frames stacked in `state` |
| `noise_scale` | Multiplier on every sensor noise half-width; 0 disables noise |
| `ideal_base_vel` | Target body-frame forward speed for `run` (m/s) |
| `ideal_yaw_rate` | Target world-frame yaw rate for `heading` (rad/s) |
| `swing_retraction` | How far a swinging foot should come toward the base, relative to standing (m) |
| `min_air_time` | Air time below which `feet_air_time` is negative (s) |
| `max_air_time` | Air time above which `feet_air_time` stops growing (s) |
| `max_stance_time` | Stance time above which `stance_time` is charged (s) |
| `soft_joint_pos_limit_factor` | Scale on the joint range used by `dof_pos_limits` |
| `termination.enabled` | Enable the base-height termination |
| `termination.base_height` | Base height below which the episode terminates (m) |
| `reward.sigmas.run`, `reward.sigmas.heading` | Widths of the `run` and `heading` Gaussians |
| `reward.weights` | Weight of each term |
| `reward.optimization` | `objectives`, `shared_objectives`, `labels`, `default_scalarization` |
