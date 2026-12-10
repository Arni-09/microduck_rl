"""BallKickAim: aim input + sideways-ball cost on top of kick-see; WalkStart twin starts from walker handover states."""
import math
import os
from types import SimpleNamespace

import torch

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck import layout
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_ball_kick_env_cfg import AIM_BANK, SEE_NOISE_STAGES

T, TW, SEE = "Mjlab-BallKickAim-Flat-MicroDuck", "Mjlab-BallKickAimWalkStart-Flat-MicroDuck", "Mjlab-BallKickSee-Flat-MicroDuck"
ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_cfg():
    see = load_env_cfg(SEE)
    for task in (T, TW):
        cfg = load_env_cfg(task)
        rw = {k: (r.func, r.weight) for k, r in cfg.rewards.items()}
        assert rw.pop("ball_lateral_speed")[0] is mdp.ball_lateral_speed
        assert cfg.rewards["ball_lateral_speed"].weight < 0          # cost function (>= 0) → negative weight
        assert rw == {k: (r.func, r.weight) for k, r in see.rewards.items()}  # nothing else changed
        assert cfg.rewards["ball_forward_velocity"].weight > 0
        for grp in ("actor", "critic"):
            assert cfg.observations[grp].terms["head_command"].func is mdp.kick_aim_obs
        ev = list(cfg.events)
        assert ev.index("kick_aim") > ev.index("reset_ball")
        assert "ball_placement" not in cfg.curriculum
        assert cfg.events["reset_ball"].params["noise_xy"] == SEE_NOISE_STAGES[-1][1]
        assert load_rl_cfg(task).experiment_name != load_rl_cfg(SEE).experiment_name
    ev = list(load_env_cfg(TW).events)
    assert ev.index("set_ground_state") < ev.index("walk_start") < ev.index("reset_ball")
    assert 0 < load_env_cfg(TW).events["walk_start"].params["prob"] < 1
    assert "walk_start" not in load_env_cfg(T).events
    assert load_rl_cfg(T).experiment_name != load_rl_cfg(TW).experiment_name


def test_bank_file():
    b = torch.load(os.path.join(ROOT, AIM_BANK))["states"]
    assert b.shape[1] == 37 and len(b) >= 500
    assert torch.isfinite(b).all()
    assert 0.10 < b[:, 28].min() and b[:, 28].max() < 0.13                    # standing trunk heights
    assert torch.rad2deg(b[:, 29:31]).abs().max() < 15                        # roughly upright


def _env(n=2):
    kd = torch.zeros(n, 2)
    kd[:, 0] = 1.0
    ball = SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_w=torch.zeros(n, 3)))
    return SimpleNamespace(device="cpu", num_envs=n, scene={"ball": ball}, _ball_kick_dir_w=kd)


def test_aim_rotates_kick_direction_and_lateral_cost():
    env = _env()
    torch.manual_seed(0)
    mdp.kick_aim_reset(env, torch.arange(2), aim_range_deg=15.0)
    a = env._kick_aim
    assert (a.abs() <= math.radians(15) + 1e-6).all()
    assert torch.allclose(env._ball_kick_dir_w, torch.stack([torch.cos(a), torch.sin(a)], 1), atol=1e-6)
    v = env.scene["ball"].data.root_link_lin_vel_w
    v[:, :2] = env._ball_kick_dir_w                     # ball goes exactly where aimed: no cost, full forward pay
    assert torch.allclose(mdp.ball_lateral_speed(env), torch.zeros(2), atol=1e-6)
    assert torch.allclose(mdp.ball_forward_velocity(env, max_speed=1.0), torch.ones(2), atol=1e-6)
    v[:, :2] = torch.tensor([1.0, 0.0])                 # ball goes along the heading instead: cost |sin(aim)|
    assert torch.allclose(mdp.ball_lateral_speed(env), torch.sin(a).abs(), atol=1e-6)
    env.__dict__.pop("_kick_ball_est", None)
    o = mdp.kick_aim_obs(env, aim_gain=0.2)
    assert torch.allclose(o[:, 2], a * 0.2) and (o[:, :2] == 0).all() and (o[:, 3] == 0).all()


class _Scene(dict):
    pass


def test_state_bank_roundtrip_keeps_new_yaw(tmp_path):
    n = 4
    torch.manual_seed(1)
    nj = layout.N_JOINTS
    qpos, qvel = torch.zeros(n, 7 + nj), torch.zeros(n, 6 + nj)
    yaw0 = torch.tensor([0.0, 1.0, -2.0, 3.0])
    qpos[:, 2] = 0.115
    qpos[:, 3:7] = mdp._quat_from_rpy(torch.full((n,), 0.05), torch.full((n,), -0.03), yaw0)
    qpos[:, 7:] = torch.randn(n, nj) * 0.1
    qvel[:, 0], qvel[:, 1] = torch.cos(yaw0) * 0.1, torch.sin(yaw0) * 0.1   # 0.1 m/s straight ahead
    qvel[:, 3:] = torch.randn(n, 3 + nj) * 0.2
    robot = SimpleNamespace(find_joints=lambda pat: (list(range(nj)), list(layout.JOINT_NAMES)))
    scene = _Scene(robot=robot)
    scene.env_origins = torch.zeros(n, 3)
    env = SimpleNamespace(device="cpu", num_envs=n, scene=scene, sim=SimpleNamespace(data=SimpleNamespace(qpos=qpos, qvel=qvel)))
    st = mdp.robot_state_for_bank(env, torch.arange(n))
    assert st.shape[1] == mdp.STATE_BANK_WIDTH
    assert torch.allclose(st[:, 2 * nj + 3:2 * nj + 5], torch.tensor([0.1, 0.0]).expand(n, 2), atol=1e-6)  # yaw-frame velocity
    path = tmp_path / "bank.pt"
    torch.save({"states": st[:1]}, path)
    new_yaw = 0.7
    qpos2, qvel2 = torch.zeros_like(qpos), torch.zeros_like(qvel)
    qpos2[:, 3:7] = mdp._quat_from_rpy(torch.zeros(n), torch.zeros(n), torch.full((n,), new_yaw))
    env.sim.data.qpos, env.sim.data.qvel = qpos2, qvel2
    mdp.reset_robot_from_state_bank(env, torch.arange(n), str(path), prob=1.0)
    assert torch.allclose(qpos2[:, 7:], qpos[:1, 7:].expand(n, nj))
    r, p, y = mdp._quat_rpy(qpos2[:, 3:7])
    assert torch.allclose(y, torch.full((n,), new_yaw), atol=1e-5)
    assert torch.allclose(r, torch.full((n,), 0.05), atol=1e-5) and torch.allclose(p, torch.full((n,), -0.03), atol=1e-5)
    assert torch.allclose(qvel2[:, :2], 0.1 * torch.tensor([math.cos(new_yaw), math.sin(new_yaw)]).expand(n, 2), atol=1e-6)


def test_legacy_state_bank_gets_a_home_mouth():
    nl = len(layout.LEGACY_JOINT_NAMES)
    old = torch.randn(3, mdp.LEGACY_STATE_BANK_WIDTH)
    new = mdp.legacy_state_bank_to_layout(old)
    assert new.shape == (3, mdp.STATE_BANK_WIDTH)
    nj, m = layout.N_JOINTS, layout.MOUTH
    keep = [i for i in range(nj) if i != m]
    assert torch.equal(new[:, keep], old[:, :nl]) and torch.equal(new[:, nj:2 * nj][:, keep], old[:, nl:2 * nl])
    assert (new[:, m] == layout.MOUTH_HOME).all() and (new[:, nj + m] == 0).all()
    assert torch.equal(new[:, 2 * nj:], old[:, 2 * nl:])


def test_shipped_bank_loads():
    import os
    st = torch.load(os.path.join(os.path.dirname(mdp.__file__), "data", "kick_handover_states.pt"))["states"]
    assert st.shape[1] in (mdp.LEGACY_STATE_BANK_WIDTH, mdp.STATE_BANK_WIDTH)
