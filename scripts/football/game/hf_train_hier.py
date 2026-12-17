#!/usr/bin/env python3
"""Run train_hier_gpu.py (the 2v2 selector trainer) as a Hugging Face Job.

The stock `train --hf-jobs` path (src/mjlab_microduck/hf_jobs.py) ships only git-tracked files, so the
skill checkpoints (ckpts/) and the BC init (football/runs/) never reach the job. This script stages them in
ONE private model repo and runs the trainer through hf_jobs' MICRODUCK_JOB_CMD hook (the job's bootstrap:
source tarball -> uv sync -> exec the command):

  plan     print the files to stage (sizes, sha256), the job spec and the in-job command. No network.
  stage    create the PRIVATE stage repo (refuses a public one) and upload the files to the same relative paths.
  push-src upload the current git-tracked source tarball to <ns>/mjlab-microduck-src as src-latest.tar.gz (for Colab).
  submit   upload the source tarball (private dataset <ns>/mjlab-microduck-src, as hf_jobs does) and start the
           job; --dry-run = plan.
  run      INSIDE the job (or Colab): download the staged files, run the trainer, upload model_*.pt every
           --upload-every iterations (+ log.csv, cfg.json, train.log) to <stage repo>/runs/<run>/, and once at the end.
  pull     download runs/<run>/{model_*.pt,log.csv,cfg.json,train.log} from <stage repo> into football/runs/<run>/.

Trainer args go after `--`; --run-name is added from this script's --run-name:

  uv run python scripts/football/game/hf_train_hier.py plan --run-name R -- --iters 250 --anchor-beta 0.2 ...
  uv run python scripts/football/game/hf_train_hier.py stage --run-name R -- ...
  uv run python scripts/football/game/hf_train_hier.py submit --run-name R --flavor l4x1 --timeout 3h -- ...

Only HF_TOKEN is forwarded (the trainer logs to a file, no wandb). Never point --stage-repo at a public repo or
a policy (ONNX) repo.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

DEFAULT_STAGE_REPO = "Arni09/microduck-football-stage"
DEFAULT_NAMESPACE = "Arni09"
TRAINER = "scripts/football/game/train_hier_gpu.py"
THIS = "scripts/football/game/hf_train_hier.py"
RUN_GLOBS = ("log.csv", "cfg.json", "train.log")


def _opt(train_args, flag, default=None):
    """Value of `flag` in an argparse-style arg list (last one wins), else default."""
    val = default
    for i, t in enumerate(train_args):
        if t == flag and i + 1 < len(train_args):
            val = train_args[i + 1]
        elif t.startswith(flag + "="):
            val = t.split("=", 1)[1]
    return val


def train_argv(run_name, train_args):
    """The trainer's argv: --run-name from this script (a different one in train_args is an error)."""
    other = _opt(train_args, "--run-name")
    if other is not None and other != run_name:
        raise ValueError(f"--run-name {other!r} in the trainer args differs from {run_name!r}")
    rest = []
    skip = False
    for t in train_args:
        if skip:
            skip = False
            continue
        if t == "--run-name":
            skip = True
            continue
        if t.startswith("--run-name="):
            continue
        rest.append(t)
    return ["--run-name", run_name, *rest]


def stage_files(train_args):
    """Repo-relative files the trainer loads that git does not ship: the walker (+ its get-up), the option
    layer's dribble / kick B (loaded in every kick mode) / reach kick, optional init/anchor selectors,
    and optional --actions / --pool-glob files."""
    from mjlab_microduck.football import walkers
    from mjlab_microduck.football.options import SkillCfg

    walker = walkers.resolve_walker(_opt(train_args, "--walker", "avgvx-guard"))
    sk = SkillCfg()
    files = [walker.walk, walker.getup, sk.dribble, sk.kick, sk.kick2,
             _opt(train_args, "--init"), _opt(train_args, "--anchor"), _opt(train_args, "--actions")]
    pool_glob = _opt(train_args, "--pool-glob")
    if pool_glob:
        if os.path.isabs(pool_glob):
            raise ValueError(f"{pool_glob}: --pool-glob must be repo-relative")
        files.extend(sorted(glob.glob(pool_glob)))
    out = []
    for f in files:
        if f and f not in out:
            if os.path.isabs(f):
                raise ValueError(f"{f}: staged files must be repo-relative (the job mirrors the paths)")
            out.append(f)
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def job_cmd(stage_repo, run_name, targv, upload_every):
    """MICRODUCK_JOB_CMD: runs in /work (the extracted source) after uv sync."""
    inner = ["uv", "run", "python", THIS, "run", "--stage-repo", stage_repo, "--run-name", run_name,
             "--upload-every", str(upload_every), "--", *targv]
    return "unset PYTHONPATH; " + " ".join(shlex.quote(t) for t in inner)


def job_spec(a, targv, src_tarball="src-<stamp>.tar.gz", sha="<HEAD>"):
    from mjlab_microduck.hf_jobs import DEFAULT_IMAGE

    env = {"MICRODUCK_IN_HF_JOB": "1", "SRC_TARBALL": src_tarball, "GIT_SHA": sha,
           "MICRODUCK_JOB_CMD": job_cmd(a.stage_repo, a.run_name, targv, a.upload_every)}
    for k in ("MICRODUCK_PLASTIC_GEARS",):           # servo-model opt-out, forwarded like hf_jobs does
        if os.environ.get(k):
            env[k] = os.environ[k]
    return dict(image=DEFAULT_IMAGE, flavor=a.flavor, timeout=a.timeout, namespace=a.namespace,
                src_repo=f"{a.namespace}/mjlab-microduck-src", env=env, secrets=["HF_TOKEN"])


def cmd_plan(a, targv):
    files = stage_files(targv)
    total = 0
    print(f"[plan] stage repo (PRIVATE model repo): {a.stage_repo}")
    print("[plan] files to stage (same relative path in the repo and in the job):")
    for f in files:
        if not os.path.isfile(f):
            print(f"  MISSING  {f}")
            continue
        n = os.path.getsize(f)
        total += n
        print(f"  {n / 1e6:7.2f} MB  {sha256(f)[:12]}  {f}")
    print(f"  total {total / 1e6:.2f} MB")
    spec = job_spec(a, targv)
    print("[plan] job spec:")
    for k in ("image", "flavor", "timeout", "namespace", "src_repo", "secrets"):
        print(f"  {k:10s} {spec[k]}")
    print("  volumes    dataset:" + spec["src_repo"] + " -> /src (read-only)")
    for k, v in spec["env"].items():
        if k != "MICRODUCK_JOB_CMD":
            print(f"  env {k}={v}")
    print("  env MICRODUCK_JOB_CMD:")
    print("    " + spec["env"]["MICRODUCK_JOB_CMD"])
    print(f"[plan] uploads: {a.stage_repo}/runs/{a.run_name}/ (model_<k*{a.upload_every}>.pt, final model, "
          f"{', '.join(RUN_GLOBS)})")
    missing = [f for f in files if not os.path.isfile(f)]
    return 1 if missing else 0


def _check_write_token(api):
    """Fail fast with an actionable message if the cached HF token is missing or read-only."""
    from huggingface_hub import get_token

    if not get_token():
        raise SystemExit("error: no HF token (run `hf auth login` or export HF_TOKEN=...)")
    try:
        info = api.whoami()
    except Exception:
        return
    role = info.get("auth", {}).get("accessToken", {}).get("role")
    if role == "read":
        raise SystemExit(
            "error: current HF token is READ-ONLY. Create a fine-grained token with repo write "
            "(+ Jobs scope for `submit`) at https://huggingface.co/settings/tokens and run "
            "`hf auth login` or export HF_TOKEN=<token>."
        )


def _private_repo(api, repo, create):
    from huggingface_hub.utils import RepositoryNotFoundError

    try:
        info = api.repo_info(repo, repo_type="model")
    except RepositoryNotFoundError:
        if not create:
            raise SystemExit(f"error: stage repo {repo} does not exist (run `stage` first)")
        api.create_repo(repo, repo_type="model", private=True)
        info = api.repo_info(repo, repo_type="model")
    if not info.private:
        raise SystemExit(f"error: {repo} is PUBLIC; refusing to stage checkpoints in it")
    return info


def cmd_stage(a, targv):
    from huggingface_hub import HfApi

    files = stage_files(targv)
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        raise SystemExit(f"error: missing local files {missing}")
    api = HfApi()
    _check_write_token(api)
    _private_repo(api, a.stage_repo, create=True)
    for f in files:
        if api.file_exists(a.stage_repo, f, repo_type="model"):
            remote = api.get_paths_info(a.stage_repo, [f], repo_type="model")[0]
            lfs = getattr(remote, "lfs", None)
            if lfs is not None and lfs.sha256 == sha256(f):
                print(f"[stage] up to date  {f}")
                continue
        print(f"[stage] uploading   {f} ({os.path.getsize(f) / 1e6:.1f} MB)")
        api.upload_file(path_or_fileobj=f, path_in_repo=f, repo_id=a.stage_repo, repo_type="model",
                        commit_message=f"stage {f}")
    print(f"[stage] done: https://huggingface.co/{a.stage_repo} (private)")
    return 0


def cmd_push_src(a, targv):
    """Upload the current repo source tarball to <ns>/mjlab-microduck-src/src-latest.tar.gz (e.g. for Colab)."""
    from huggingface_hub import HfApi

    from mjlab_microduck import hf_jobs as H

    api = HfApi()
    _check_write_token(api)
    src_repo = f"{a.namespace}/mjlab-microduck-src"
    with tempfile.TemporaryDirectory() as td:
        tar = Path(td) / "src-latest.tar.gz"
        sha = H._build_tarball(H._repo_root(), tar)
        print(f"[src] HEAD={sha}, {tar.stat().st_size / 1e6:.1f} MB -> {src_repo}/src-latest.tar.gz")
        api.create_repo(src_repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(tar), path_in_repo="src-latest.tar.gz", repo_id=src_repo,
                        repo_type="dataset", commit_message=f"update src-latest ({sha[:8]})")
    print(f"[src] done: https://huggingface.co/datasets/{src_repo}")
    return 0


def cmd_pull(a, targv):
    """Download runs/<run-name>/{model_*.pt,log.csv,cfg.json,train.log} into football/runs/<run-name>/."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    _private_repo(api, a.stage_repo, create=False)
    prefix = f"runs/{a.run_name}/"
    remote_files = [f for f in api.list_repo_files(a.stage_repo, repo_type="model") if f.startswith(prefix)]
    if not remote_files:
        raise SystemExit(f"error: no files found under {prefix} in {a.stage_repo}")
    dst_dir = Path("football/runs") / a.run_name
    dst_dir.mkdir(parents=True, exist_ok=True)
    for rf in sorted(remote_files):
        name = rf[len(prefix):]
        cached = hf_hub_download(a.stage_repo, rf, repo_type="model")
        dst = dst_dir / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, dst)
        print(f"[pull] {dst} ({dst.stat().st_size / 1e6:.2f} MB)")
    print(f"[pull] done: {dst_dir}")
    return 0


def cmd_submit(a, targv):
    if a.dry_run:
        return cmd_plan(a, targv)
    from huggingface_hub import HfApi, Volume, get_token

    from mjlab_microduck import hf_jobs as H

    api = HfApi()
    _check_write_token(api)
    _private_repo(api, a.stage_repo, create=False)
    files = stage_files(targv)
    absent = [f for f in files if not api.file_exists(a.stage_repo, f, repo_type="model")]
    if absent:
        raise SystemExit(f"error: not staged in {a.stage_repo}: {absent} (run `stage`)")
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    with tempfile.TemporaryDirectory() as td:
        tar = Path(td) / f"src-{stamp}.tar.gz"
        sha = H._build_tarball(H._repo_root(), tar)
        spec = job_spec(a, targv, tar.name, sha)
        print(f"[src] HEAD={sha}, {tar.stat().st_size / 1e6:.1f} MB -> {spec['src_repo']}")
        api.create_repo(spec["src_repo"], repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(tar), path_in_repo=tar.name, repo_id=spec["src_repo"],
                        repo_type="dataset")
    job = api.run_job(image=spec["image"], command=["bash", "-c", H.BOOTSTRAP], env=spec["env"],
                      secrets={"HF_TOKEN": get_token()}, flavor=a.flavor, timeout=a.timeout,
                      volumes=[Volume(type="dataset", source=spec["src_repo"], mount_path="/src", read_only=True)],
                      namespace=a.namespace)
    print(f"[job] id {job.id}  url {getattr(job, 'url', '')}")
    print(f"[job] checkpoints -> https://huggingface.co/{a.stage_repo}/tree/main/runs/{a.run_name}")
    return 0


def _ckpt_iter(p):
    try:
        return int(p.stem.split("_")[1])
    except (IndexError, ValueError):
        return None


def upload_pass(api, repo, run_dir, run_name, every, sent, final=False):
    """One commit with the new model_<k*every>.pt (and on the final pass the last model_*.pt) + the logs."""
    from huggingface_hub import CommitOperationAdd

    ck = sorted((p for p in run_dir.glob("model_*.pt") if _ckpt_iter(p) is not None), key=_ckpt_iter)
    pick = [p for p in ck if _ckpt_iter(p) % every == 0]
    if final and ck:
        pick.append(ck[-1])
    new = [p for p in dict.fromkeys(pick) if p.name not in sent]
    if not new and not final:
        return 0
    ops = [CommitOperationAdd(path_in_repo=f"runs/{run_name}/{p.name}", path_or_fileobj=str(p)) for p in new]
    ops += [CommitOperationAdd(path_in_repo=f"runs/{run_name}/{g}", path_or_fileobj=str(run_dir / g))
            for g in RUN_GLOBS if (run_dir / g).is_file()]
    api.create_commit(repo_id=repo, repo_type="model", operations=ops,
                      commit_message=f"{run_name}: {', '.join(p.name for p in new) or 'logs'}")
    sent.update(p.name for p in new)
    return len(new)


def cmd_run(a, targv):
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    _private_repo(api, a.stage_repo, create=False)
    for f in stage_files(targv):
        src = hf_hub_download(a.stage_repo, f, repo_type="model")
        os.makedirs(os.path.dirname(f) or ".", exist_ok=True)
        if not os.path.exists(f):
            os.symlink(src, f)
        print(f"[run] staged {f}", flush=True)
    run_dir = Path("football/runs") / a.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "train.log", "a")
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env.pop("PYTHONPATH", None)
    print(f"[run] {sys.executable} {TRAINER} {' '.join(targv)}", flush=True)
    proc = subprocess.Popen([sys.executable, TRAINER, *targv], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env=env)
    sent: set[str] = set()
    stop = threading.Event()

    def watcher():
        while not stop.wait(a.poll_s):
            try:
                n = upload_pass(api, a.stage_repo, run_dir, a.run_name, a.upload_every, sent)
                if n:
                    print(f"[upload] {n} checkpoint(s)", flush=True)
            except Exception as e:                       # a failed pass retries on the next one
                print(f"[upload] failed: {e}", flush=True)

    th = threading.Thread(target=watcher, daemon=True)
    th.start()
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log.write(line)
        log.flush()
    rc = proc.wait()
    stop.set()
    th.join()
    log.close()
    print(f"[run] trainer exit {rc}; final upload", flush=True)
    for attempt in range(3):
        try:
            upload_pass(api, a.stage_repo, run_dir, a.run_name, a.upload_every, sent, final=True)
            break
        except Exception as e:
            print(f"[upload] final pass failed ({attempt + 1}/3): {e}", flush=True)
            time.sleep(30)
    else:
        return rc or 1
    print(f"[run] uploaded: {sorted(sent)}", flush=True)
    return rc


def parse(argv):
    if "--" in argv:
        i = argv.index("--")
        argv, targs = argv[:i], argv[i + 1:]
    else:
        targs = []
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["plan", "stage", "push-src", "submit", "run", "pull"])
    ap.add_argument("--run-name", required=False, default=None)
    ap.add_argument("--stage-repo", default=DEFAULT_STAGE_REPO)
    ap.add_argument("--namespace", default=DEFAULT_NAMESPACE)
    ap.add_argument("--flavor", default="l4x1")
    ap.add_argument("--timeout", default="3h")
    ap.add_argument("--upload-every", type=int, default=50)
    ap.add_argument("--poll-s", type=float, default=60.0)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd != "push-src" and not a.run_name:
        ap.error(f"--run-name is required for `{a.cmd}`")
    return a, ([] if a.cmd in ("push-src", "pull") else train_argv(a.run_name, targs))


def main(argv=None):
    a, targv = parse(sys.argv[1:] if argv is None else argv)
    dispatch = {"plan": cmd_plan, "stage": cmd_stage, "push-src": cmd_push_src,
                "submit": cmd_submit, "run": cmd_run, "pull": cmd_pull}
    return dispatch[a.cmd](a, targv)


if __name__ == "__main__":
    sys.exit(main())
