#!/usr/bin/env python3
"""Tile frames of an mp4 into one image (for inspecting match videos without a player).
  uv run scripts/football/game/contact_sheet.py in.mp4 out.png --every 4.0 --cols 4"""
import argparse
import imageio.v3 as iio
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("out")
ap.add_argument("--every", type=float, default=4.0); ap.add_argument("--cols", type=int, default=4)
ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--count", type=int, default=12)
ap.add_argument("--scale", type=int, default=2)
a = ap.parse_args()
fps = 25
idx = [int((a.start + k * a.every) * fps) for k in range(a.count)]
import imageio
rd = imageio.get_reader(a.video)
tiles = []
for i in idx:
    try:
        tiles.append(rd.get_data(i)[::a.scale, ::a.scale])
    except IndexError:
        break
while len(tiles) % a.cols:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.concatenate(tiles[r:r + a.cols], 1) for r in range(0, len(tiles), a.cols)]
iio.imwrite(a.out, np.concatenate(rows, 0))
