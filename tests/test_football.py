"""Football (3v3) invariants: observation symmetry, goal logic, ball physics,
the vectorized BAM controller, rewards, and the numpy actor used in workers."""

import math
import os
import sys

import mujoco
import numpy as np
import pytest

from mjlab_microduck.football import field as F
from mjlab_microduck.football.obs import ACTOR_DIM, CRITIC_DIM, build_obs

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LL_POLICY = os.path.join(REPO, "football/policies/velstand.onnx")
needs_policy = pytest.mark.skipif(not os.path.exists(LL_POLICY),
                                  reason="football/policies/velstand.onnx not downloaded")


def _random_state(rng, n=6):
    return dict(pos=rng.uniform(-1, 1, (n, 2)), yaw=rng.uniform(-np.pi, np.pi, n),
                vel=rng.normal(0, 0.1, (n, 2)), fallen=rng.random(n) < 0.2,
                ball_pos=rng.uniform(-1, 1, 2), ball_vel=rng.normal(0, 0.3, 2))


def test_obs_dims():
    a, c = build_obs(_random_state(np.random.default_rng(0)), np.zeros(6, int))
    assert a.shape == (6, ACTOR_DIM) and c.shape == (6, CRITIC_DIM)
    assert np.isfinite(a).all() and np.isfinite(c).all()


def test_obs_team_symmetry():
    """Rotating the world 180 deg and swapping the teams must give every player the
    same observation as its counterpart: one policy plays both sides."""
    rng = np.random.default_rng(1)
    s = _random_state(rng)
    prev = rng.integers(0, F.N_ACTIONS, 6)
    swap = np.r_[3:6, 0:3]
    m = dict(pos=-s["pos"][swap], yaw=s["yaw"][swap] + np.pi, vel=-s["vel"][swap], fallen=s["fallen"][swap],
             ball_pos=-s["ball_pos"], ball_vel=-s["ball_vel"])
    a1, c1 = build_obs(s, prev)
    a2, c2 = build_obs(m, prev[swap])
    np.testing.assert_allclose(a1, a2[swap], atol=1e-5)
    np.testing.assert_allclose(c1, c2[swap], atol=1e-5)


def test_goal_logic():
    L2, G2, r = F.FIELD_L / 2, F.GOAL_W / 2, F.BALL_R
    assert F.goal_scored(L2 + r + 0.01, 0.0) == 1
    assert F.goal_scored(-L2 - r - 0.01, 0.1) == -1
    assert F.goal_scored(L2, 0.0) == 0                      # on the line: not yet
    assert F.goal_scored(L2 + r + 0.01, G2 + 0.01) == 0     # wide of the mouth


def test_action_set_moves_the_walker():
    """Every primitive except 'stand' must be outside velstand's deadband
    (|vx| <= 0.2 or |wz| <= 0.75 alone -> it stands still; see calibration)."""
    for k, (vx, vy, wz) in enumerate(F.ACTIONS):
        if k == 0:
            assert (vx, vy, wz) == (0.0, 0.0, 0.0)
        else:
            assert abs(vx) >= 0.3 or abs(wz) >= 1.0 or abs(vy) >= 0.3, F.ACTIONS[k]


def test_ball_model():
    """The ball's CoM is at its centre (an off-centre CoM pumped energy into a
    rolling ball) and rolling resistance decelerates it."""
    from mjlab_microduck.football.physics import build_spec
    m = build_spec(0, walls=False).compile()
    b = m.body("ball").id
    np.testing.assert_allclose(m.body_ipos[b], 0.0, atol=1e-12)
    assert m.geom_condim[m.geom("ball_geom").id] == 6
    d = mujoco.MjData(m)
    m.opt.timestep = 0.005
    v = m.joint("ball_free").dofadr[0]
    d.qpos[m.joint("ball_free").qposadr[0] + 2] = F.BALL_R
    d.qvel[v] = 0.6
    d.qvel[v + 4] = 0.6 / F.BALL_R
    speeds = []
    for _ in range(400):
        mujoco.mj_step(m, d)
        speeds.append(np.linalg.norm(d.qvel[v:v + 2]))
    assert max(speeds) <= 0.61
    assert 0.05 < speeds[-1] < 0.5


@needs_policy
def test_physics_build_and_vecbam_dof_mapping():
    from mjlab_microduck.football.physics import FootballPhysics, PhysicsCfg
    P = FootballPhysics(PhysicsCfg())
    m = P.model
    assert m.nu == 6 * 15
    # VecBam joint addressing: DOF ids of the actuated joints, robot by robot.
    for i in range(6):
        for k, name in enumerate(P._robot_acts[i]):
            j = m.actuator(name).trnid[0]
            assert P.bam.didx[i, k] == m.jnt_dofadr[j]
            assert m.joint(j).name == name   # actuators are named after their joints
    # Per-robot batteries.
    P.reset()
    assert P.bam.vin.shape == (6, 1) and len(np.unique(P.bam.vin)) == 6
    P.hl_step(np.zeros((6, 3)))
    # The friction-dof constraint ids are DOF indices that belong to actuated joints.
    n = P.data.nefc
    ids = P.data.efc_id[:n][P.data.efc_type[:n] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF]
    assert len(ids) and set(ids.tolist()) <= set(P.bam.didx.ravel().tolist())


@needs_policy
def test_standing_is_stable_and_goal_rewards_zero_sum():
    from mjlab_microduck.football.env import EnvCfg, FootballEnv
    from mjlab_microduck.football.physics import PhysicsCfg
    env = FootballEnv(EnvCfg(physics=PhysicsCfg(seed=0), random_kickoff_prob=0.0, episode_s=2.0))
    env.reset()
    for _ in range(20):
        _, _, r, done, info = env.step(np.zeros(6, int))
    assert done and not env.state()["fallen"].any()
    # Teleport the ball over the +x goal line: team 0 scores.
    env.phys.data.qpos[env.phys.ball_q:env.phys.ball_q + 2] = [F.FIELD_L / 2 + 0.06, 0.0]
    env.phys.data.qvel[env.phys.ball_v:env.phys.ball_v + 2] = [0.5, 0.0]
    env.t = 0
    _, _, r, _, info = env.step(np.zeros(6, int))
    assert info["goal"] == 1 and info["score"][0] == 1
    assert (r[:3] > 5).all() and (r[3:] < -5).all()


def test_numpy_actor_matches_torch():
    torch = pytest.importorskip("torch")
    from mjlab_microduck.football.policy import ActorCritic, NumpyActor
    torch.manual_seed(0)
    net = ActorCritic()
    for p in net.parameters():
        p.data.normal_(0, 0.1)
    x = np.random.default_rng(0).normal(size=(6, ACTOR_DIM)).astype(np.float32)
    na = NumpyActor({k: v.numpy() for k, v in net.state_dict().items()})
    np.testing.assert_allclose(na.logits(x), net.actor(torch.tensor(x)).detach().numpy(), atol=1e-4)


def test_scripted_actions_valid():
    from mjlab_microduck.football import scripted
    rng = np.random.default_rng(3)
    for _ in range(50):
        a = scripted.all_actions(_random_state(rng))
        assert a.shape == (6,) and ((a >= 0) & (a < F.N_ACTIONS)).all()
