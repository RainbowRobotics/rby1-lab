"""Scratch analysis: per-term rewards, action sizes and per-joint errors of a dance policy vs zero actions."""
import argparse
from isaaclab.app import add_launcher_args, launch_simulation
parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Rby1Lab-Dance-RBY1-M")
parser.add_argument("--policy", choices=("checkpoint", "zero"), default="checkpoint")
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--num_envs", type=int, default=8)
parser.add_argument("--output", required=True)
parser.add_argument("--random_start", action="store_true")
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()
import json, math
import gymnasium as gym, numpy as np, torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config
import rby1_lab.tasks  # noqa
from rby1_lab.tasks.dance.mdp.rewards import capsule_distances

def main():
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, "rsl_rl_cfg_entry_point", play_mode=True, overrides=overrides)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    env_cfg.scene.num_envs = args_cli.num_envs
    if not args_cli.random_start:
        env_cfg.events.reset_to_reference.params.update({"random_start": False, "joint_position_noise": 0.0})
        env_cfg.episode_length_s = 1.0e4
    env_cfg.observations.policy.enable_corruption = False
    with launch_simulation(env_cfg, args_cli):
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        base = env.unwrapped; dev = base.device
        if args_cli.policy == "checkpoint":
            runner = create_rsl_rl_runner(env, agent_cfg); runner.load(args_cli.checkpoint); policy = runner.get_inference_policy(device=dev)
        else:
            policy = lambda o: torch.zeros(env.num_envs, env.num_actions, device=dev)
        rm = base.reward_manager; names = list(rm._term_names)
        cmd = base.command_manager.get_term("motion"); jt = base.action_manager.get_term("joints")
        steps = int(math.floor(cmd.motion.duration / base.step_dt)) if not args_cli.random_start else 300
        sums = torch.zeros(len(names), device=dev); n = 0
        act_abs, jerr, caps, near = [], [], [], []
        obs = env.get_observations()
        for s in range(steps):
            with torch.inference_mode():
                a = policy(obs)
                obs, rew, dones, _ = env.step(a)
            sums += rm._step_reward.mean(0) * base.step_dt; n += 1
            act_abs.append(a[:, :22].abs().mean(0).cpu())
            jerr.append((cmd.robot.data.joint_pos.torch[:, cmd.joint_ids] - cmd.ref_joint_pos).abs().mean(0).cpu())
            d = capsule_distances(base).min(dim=1).values; caps.append(d.cpu()); near.append((a[:, :22].abs().mean(1)).cpu())
        caps = torch.stack(caps); near = torch.stack(near)
        out = {"policy": args_cli.policy, "overrides": overrides, "steps": n,
               "reward_per_second": {k: round(float(v) / (n * base.step_dt), 4) for k, v in zip(names, sums.tolist())},
               "reward_total_per_second": round(float(sums.sum()) / (n * base.step_dt), 3),
               "mean_abs_action_per_joint": dict(zip(cmd.joint_names, [round(x, 3) for x in torch.stack(act_abs).mean(0).tolist()])),
               "mean_abs_joint_error_deg": dict(zip(cmd.joint_names, [round(math.degrees(x), 2) for x in torch.stack(jerr).mean(0).tolist()])),
               "frac_steps_capsule_below_4cm": round(float((caps < 0.04).float().mean()), 3),
               "mean_abs_action_when_below_4cm": round(float(near[caps < 0.04].mean()) if (caps < 0.04).any() else float("nan"), 3),
               "mean_abs_action_when_above_6cm": round(float(near[caps > 0.06].mean()) if (caps > 0.06).any() else float("nan"), 3)}
        json.dump(out, open(args_cli.output, "w"), indent=1); print(json.dumps(out)[:400])
main()
