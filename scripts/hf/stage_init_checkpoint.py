"""Run inside an HF Job before training: stage $INIT_CKPT for the task in
$TRAIN_ARGS and print (last line) the extra train args that load it.
See `--init-checkpoint` in mjlab_microduck/hf_jobs.py."""

import os
import shlex

from mjlab_microduck.hf_jobs import stage_init_checkpoint

task = shlex.split(os.environ["TRAIN_ARGS"])[0]
print(shlex.join(stage_init_checkpoint(os.environ["INIT_CKPT"], task)))
