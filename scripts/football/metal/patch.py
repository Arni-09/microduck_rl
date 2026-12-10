"""Port DavidDobas's mjlab/mujoco_warp Metal patches onto mjlab 1.3.0 + mujoco_warp 3.8.1 (idempotent).

  .venv-metal/bin/python scripts/football/metal/patch.py   # done by scripts/football/metal/setup.sh
"""
from pathlib import Path

import mjlab
import mujoco_warp

MJ = Path(mjlab.__file__).parent
MW = Path(mujoco_warp.__file__).parent / "_src"

DEVICE_HELPER = '''"""Maps the torch device mjlab runs on to the Warp device that simulates (Metal port)."""
import os

import warp as wp


def sim_device(device: str) -> str:
  override = os.environ.get("MJLAB_SIM_DEVICE")
  if override:
    return override
  if device == "cpu" and getattr(wp, "is_metal_available", lambda: False)():
    return "metal:0"
  return device


def synchronize(device) -> None:
  if getattr(device, "is_metal", False):
    wp.synchronize_device(device)
'''

EDITS = {
  MJ / "sim/sim.py": [
    ("from mjlab.sim.sim_data import TorchArray, WarpBridge\n",
     "from mjlab.sim.sim_data import TorchArray, WarpBridge\nfrom mjlab.utils.device import sim_device, synchronize\n"),
    ("    self.wp_device = wp.get_device(self.device)\n",
     "    self.wp_device = wp.get_device(sim_device(self.device))\n"),
    ("      self._wp_model.opt.contact_sensor_maxmatch = cfg.contact_sensor_maxmatch\n",
     "      self._wp_model.opt.contact_sensor_maxmatch = cfg.contact_sensor_maxmatch\n"
     "      if getattr(self.wp_device, 'is_metal', False):\n"
     "        self._wp_model.opt.graph_conditional = False  # Metal graphs can't evaluate loop conditions\n"),
    ("      else:\n        mjwarp.forward(self.wp_model, self.wp_data)\n",
     "      else:\n        mjwarp.forward(self.wp_model, self.wp_data)\n    synchronize(self.wp_device)\n"),
    ("        else:\n          mjwarp.step(self.wp_model, self.wp_data)\n",
     "        else:\n          mjwarp.step(self.wp_model, self.wp_data)\n    synchronize(self.wp_device)\n"),
    ("      else:\n        mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)\n",
     "      else:\n        mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)\n    synchronize(self.wp_device)\n"),
    ("        self._sense_kernel()\n\n    ctx.finalize()",
     "        self._sense_kernel()\n    synchronize(self.wp_device)\n\n    ctx.finalize()"),
    ("    if not self.wp_device.is_cuda:\n      return False\n",
     "    if getattr(self.wp_device, 'is_metal', False):\n      return True\n"
     "    if not self.wp_device.is_cuda:\n      return False\n"),
  ],
  MJ / "sim/sim_data.py": [
    ("self._is_cuda = not self._wp_array.device.is_cpu", "self._is_cuda = self._wp_array.device.is_cuda"),
  ],
  MJ / "sensor/sensor_context.py": [
    ("import warp as wp\n", "import warp as wp\n\nfrom mjlab.utils.device import sim_device\n"),
    ("self.wp_device = wp.get_device(device)", "self.wp_device = wp.get_device(sim_device(device))"),
  ],
  MJ / "sensor/raycast_sensor.py": [
    ("import warp as wp\n", "import warp as wp\n\nfrom mjlab.utils.device import sim_device\n"),
    ("self._wp_device = wp.get_device(device)", "self._wp_device = wp.get_device(sim_device(device))"),
  ],
  MW / "sensor.py": [  # unreachable branch read an undefined var; warp 1.17 codegen rejects it
    ("  else:  # UNKNOWN\n    axis = wp.vec3(xmat[0, frame_axis], xmat[1, frame_axis], xmat[2, frame_axis])\n",
     "  else:  # UNKNOWN\n    axis = wp.vec3(0.0)\n"),
  ],
  MW / "solver.py": [
    ("      sum_val += wp.tile_matmul(J_ki, J_kj)\n", "      wp.tile_matmul(J_ki, J_kj, sum_val)\n"),
  ],
}

(MJ / "utils/device.py").write_text(DEVICE_HELPER)
for path, edits in EDITS.items():
  s = path.read_text()
  if "# metal-patched" in s:
    continue
  for old, new in edits:
    assert old in s, f"{path.name}: patch site not found: {old[:60]!r}"
    s = s.replace(old, new)
  path.write_text(s + "\n# metal-patched\n")
  print("patched", path.relative_to(path.parents[2]))
