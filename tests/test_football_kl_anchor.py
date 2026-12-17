"""KL-anchor search (card t_3fb0972d): the anchor-weight schedule of train_hier_gpu.py and the HF Jobs path
for the football trainer (scripts/football/game/hf_train_hier.py). CPU only, no network."""
import importlib.util
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / "scripts" / "football" / "game"

BC = "football/runs/selector2v2-bc-hierdyn-s1/model_0.pt"
ABLATION_ARGS = ["--iters", "250", "--seed", "1", "--init", BC, "--n-per-team", "2", "--pitch", "2.4", "1.6", "0.5",
                 "--opp-scripted", "hier-dribble", "--walker", "avgvx-guard", "--kick-mode", "reach",
                 "--save-every", "50", "--anchor-beta", "0.2"]


def _load(name):
    env = dict(os.environ)
    try:
        spec = importlib.util.spec_from_file_location(name, GAME / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:                        # train_hier_gpu pins CUDA_VISIBLE_DEVICES at import
        os.environ.clear()
        os.environ.update(env)
    return mod


@pytest.fixture(scope="module")
def T():
    return _load("train_hier_gpu")


@pytest.fixture(scope="module")
def H():
    return _load("hf_train_hier")


def test_anchor_beta_decay_schedule(T):
    f = T.anchor_beta_at
    assert f(0, 0.05, 0.0, 250) == pytest.approx(0.05)
    assert f(125, 0.05, 0.0, 250) == pytest.approx(0.025)
    assert f(250, 0.05, 0.0, 250) == pytest.approx(0.0)
    assert f(249, 0.05, 0.0, 250) > 0                      # the last trained iteration still has a little anchor
    for k in (0, 125, 250):                                # no --anchor-beta-final = constant (the old behaviour)
        assert f(k, 0.05, None, 250) == 0.05
        assert f(k, 0.2, None, 250) == 0.2
        assert f(k, 0.0, None, 250) == 0.0


def test_beta_zero_keeps_anchor_out_of_the_loss(T):
    torch.manual_seed(0)
    net = torch.nn.Linear(4, 3)
    x = torch.randn(8, 4)
    lp_anchor = torch.log_softmax(torch.randn(8, 3), -1)

    def grads(beta, warm=False):
        net.zero_grad()
        logits = net(x)
        loss = logits.pow(2).mean()                         # stands in for pg - ent + vloss
        base = loss
        with torch.set_grad_enabled(beta > 0 and not warm):
            akl = (lp_anchor.exp() * (lp_anchor - torch.log_softmax(logits, -1))).sum(-1).mean()
        out = T.add_anchor(loss, akl, beta, warm)
        out.backward()
        return out is base, akl.requires_grad, net.weight.grad.clone(), akl.item()

    same0, req0, g0, akl0 = grads(0.0)
    assert same0 and not req0 and akl0 > 0                  # stat still computed, never in the graph
    same_w, _, g_w, _ = grads(0.2, warm=True)
    assert same_w and torch.equal(g0, g_w)                  # critic warm-up: same as beta 0
    same2, req2, g2, _ = grads(0.2)
    assert not same2 and req2 and not torch.allclose(g0, g2)


def test_anchor_kl_forward_and_reverse(T):
    # identical distributions (including constant shift on logits) -> 0
    logits = torch.tensor([[1.0, -0.5, 0.25], [0.0, 2.0, -1.0]], dtype=torch.float64)
    lp_same = torch.log_softmax(logits, -1)
    assert float(T.anchor_kl(logits + 3.7, lp_same, mode="forward")) == pytest.approx(0.0, abs=1e-12)
    assert float(T.anchor_kl(logits + 3.7, lp_same, mode="reverse")) == pytest.approx(0.0, abs=1e-12)
    # default mode is reverse
    p = torch.tensor([[0.9, 0.1]], dtype=torch.float64)      # policy
    q = torch.tensor([[0.5, 0.5]], dtype=torch.float64)      # anchor
    lp_p, lp_q = p.log(), q.log()
    kl_rev = float(T.anchor_kl(lp_p, lp_q))
    kl_rev_exp = float((p * (lp_p - lp_q)).sum())
    kl_fwd = float(T.anchor_kl(lp_p, lp_q, mode="forward"))
    kl_fwd_exp = float((q * (lp_q - lp_p)).sum())
    assert kl_rev > 0 and kl_fwd > 0
    assert kl_rev == pytest.approx(kl_rev_exp, rel=1e-12)
    assert kl_fwd == pytest.approx(kl_fwd_exp, rel=1e-12)
    assert not math.isclose(kl_rev, kl_fwd, rel_tol=1e-3)    # asymmetric on skewed distributions
    with pytest.raises(ValueError):
        T.anchor_kl(lp_p, lp_q, mode="symmetric")


def test_trainer_uses_the_schedule(T):
    src = (GAME / "train_hier_gpu.py").read_text()
    assert "loss = add_anchor(loss, akl, beta, warm)" in src
    assert "a.anchor_beta * akl" not in src
    assert "beta = anchor_beta_at(it - start_it, a.anchor_beta, a.anchor_beta_final, a.iters)" in src
    assert "anchor_kl(dist.logits, lp_anchor, mode=a.anchor_kl_mode)" in src
    assert "ad.std(unbiased=False)" in src


def test_stage_files_cover_everything_the_trainer_loads(H):
    from mjlab_microduck.football import walkers
    from mjlab_microduck.football.options import SkillCfg

    files = H.stage_files(ABLATION_ARGS)
    w = walkers.WALKERS["avgvx-guard"]
    sk = SkillCfg()
    assert files == [w.walk, w.getup, sk.dribble, sk.kick, sk.kick2, BC]
    assert files == ["ckpts/walkspeed-avgvx-from-walk38250-s1/model_299.pt", "ckpts/pollen-stand/model_9750.pt",
                     "ckpts/dribble-dir-from-head750-s1/model_499.pt",
                     "ckpts/kick-aim-walkstart-from-kicksee499-s1/model_999.pt",
                     "ckpts/kick-launch-from-reach499-s1/model_200.pt", BC]
    # an explicit, different anchor is staged too
    assert H.stage_files(ABLATION_ARGS + ["--anchor", "football/runs/x/model_5.pt"])[-1] == "football/runs/x/model_5.pt"
    # from-scratch (no --init) succeeds and omits init
    scratch = H.stage_files(["--walker", "avgvx-guard", "--kick-mode", "reach"])
    assert scratch == [w.walk, w.getup, sk.dribble, sk.kick, sk.kick2]
    # --actions is staged when provided
    assert H.stage_files(["--actions", "football/actions.json"])[-1] == "football/actions.json"
    with pytest.raises(ValueError):
        H.stage_files(["--init", "/abs/model_0.pt"])
    with pytest.raises(ValueError):
        H.stage_files(["--pool-glob", "/abs/*.pt"])


def test_parse_push_src_and_pull(H):
    a, targv = H.parse(["push-src"])
    assert a.cmd == "push-src" and a.run_name is None and targv == []
    a, targv = H.parse(["pull", "--run-name", "r1"])
    assert a.cmd == "pull" and a.run_name == "r1" and targv == []
    with pytest.raises(SystemExit):
        H.parse(["pull"])


def test_should_stop_plateau(T):
    f = T.should_stop_plateau
    # Flat scr_gd + low past_gd -> stops at min_iters when enough windows exist
    flat = [0.25] * 20 + [0.26] * 20 + [0.265] * 20
    low_past = [0.01] * 60
    assert not f(flat, low_past, 60, min_iters=60, window=20, patience=0, delta=0.03, past_delta=0.03)
    assert not f(flat, low_past, 50, min_iters=60, window=20, patience=2, delta=0.03, past_delta=0.03)
    assert f(flat, low_past, 60, min_iters=60, window=20, patience=2, delta=0.03, past_delta=0.03)
    # Still beating past snapshots -> do NOT stop even if scr_gd is flat
    assert not f(flat, [0.10] * 60, 60, min_iters=60, window=20, patience=2, delta=0.03, past_delta=0.03)
    # Rising scr_gd -> do NOT stop
    rising = [0.20] * 20 + [0.30] * 20 + [0.40] * 20
    assert not f(rising, low_past, 60, min_iters=60, window=20, patience=2, delta=0.03, past_delta=0.03)


def test_job_spec_and_command(H):
    a, targv = H.parse(["submit", "--run-name", "football-selector2v2-beta02-s1", "--dry-run", "--", *ABLATION_ARGS])
    assert targv[:2] == ["--run-name", "football-selector2v2-beta02-s1"] and targv[2:] == ABLATION_ARGS
    spec = H.job_spec(a, targv)
    assert spec["secrets"] == ["HF_TOKEN"]
    assert not any("WANDB" in k for k in spec["env"])
    cmd = spec["env"]["MICRODUCK_JOB_CMD"]
    assert cmd.startswith("unset PYTHONPATH; uv run python scripts/football/game/hf_train_hier.py run ")
    assert "--stage-repo Arni09/microduck-football-stage" in cmd and "--anchor-beta 0.2" in cmd
    assert spec["env"]["MICRODUCK_IN_HF_JOB"] == "1"
    with pytest.raises(ValueError):
        H.parse(["plan", "--run-name", "a", "--", "--run-name", "b", "--init", BC])


def test_upload_pass_every_50_and_final(H, tmp_path):
    for k in (10, 50, 60, 100, 250, 253):
        (tmp_path / f"model_{k}.pt").write_bytes(b"x")
    (tmp_path / "log.csv").write_text("iter\n")
    (tmp_path / "policy.pt").write_bytes(b"x")
    commits = []
    api = SimpleNamespace(create_commit=lambda **kw: commits.append([o.path_in_repo for o in kw["operations"]]))
    sent = set()
    assert H.upload_pass(api, "r", tmp_path, "run", 50, sent) == 3
    assert commits[-1] == ["runs/run/model_50.pt", "runs/run/model_100.pt", "runs/run/model_250.pt",
                           "runs/run/log.csv"]
    assert H.upload_pass(api, "r", tmp_path, "run", 50, sent) == 0 and len(commits) == 1   # nothing new: no commit
    H.upload_pass(api, "r", tmp_path, "run", 50, sent, final=True)
    assert commits[-1] == ["runs/run/model_253.pt", "runs/run/log.csv"]             # the STOP / last save + logs
