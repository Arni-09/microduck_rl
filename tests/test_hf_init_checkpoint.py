"""--init-checkpoint: ref parsing and in-job staging (no network)."""
import pytest

from mjlab_microduck import hf_jobs


def test_parse_hf_ref():
    assert hf_jobs.parse_hf_ref("hf://org/run/dribble/2026-10-15_x/model_2500.pt") == (
        "org/run", "dribble/2026-10-15_x/model_2500.pt",
    )
    for bad in ("hf://org/model_1.pt", "hf://org/run/notes.txt", "org/run/model_1.pt"):
        with pytest.raises(ValueError):
            hf_jobs.parse_hf_ref(bad)


def test_stage_puts_checkpoint_where_the_loader_looks(tmp_path):
    src = tmp_path / "model_38250.pt"
    src.write_bytes(b"ckpt")
    logs = tmp_path / "logs"
    args = hf_jobs.stage_init_checkpoint(str(src), "Mjlab-Dribble-Flat-MicroDuck", logs)
    assert (logs / "dribble" / "init" / "model_38250.pt").read_bytes() == b"ckpt"
    assert args == ["--agent.resume", "True", "--agent.load-run", "init",
                    "--agent.load-checkpoint", "model_38250.pt"]


def test_bootstrap_stages_before_training():
    b = hf_jobs.BOOTSTRAP
    assert "stage_init_checkpoint.py" in b
    assert b.index("stage_init_checkpoint.py") < b.index("uv run train $TRAIN_ARGS")
