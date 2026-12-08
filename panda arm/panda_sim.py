"""Execute ArmGrid waypoints on the Franka Panda in PyBullet (via panda-gym).

Each grid state (x, y, z, tilt) is an end-effector pose above panda-gym's table: x runs along the table's
width (world y, from -0.22 m to 0.22 m), y across it (world x), z up from the table top, and tilt rotates the
gripper (and the cup it holds) 50 degrees about the world -y axis (away from the base; tilting towards it
puts the far waypoints out of reach). The robot base sits at (-0.6, 0, 0) as in
panda-gym's own tasks. Poses are reached with PyBullet's inverse kinematics and set kinematically (no
dynamics), which is enough to check that every waypoint is reachable and to draw the routes on the real arm.

    uv run python "panda arm/panda_sim.py" --check     # IK error at every waypoint, per task
    uv run python "panda arm/panda_sim.py" --replay "panda arm/results/laptop_seed0_q30000_human50/runs.csv" 155
        # play one run of the experiment (by id) and save a GIF to panda arm/results/videos/

The learning itself runs on the grid (`armgrid.py`); this module needs the optional `sim` dependencies.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Optional

import numpy as np
from panda_gym.envs.robots.panda import Panda
from panda_gym.pybullet import PyBullet

from armgrid import TASKS, ArmGrid, State

CELL = 0.04  # m between neighbouring waypoints in x and y
Z0, CELL_Z = 0.05, 0.05  # height of the lowest layer and between layers
TILT = math.radians(50)
DOWN = np.array([1.0, 0.0, 0.0, 0.0])  # panda-gym's gripper-down orientation (x, y, z, w)
COLORS = {'obstacle': np.array([0.3, 0.3, 0.35, 1.0]), 'laptop': np.array([0.15, 0.15, 0.2, 1.0]),
          'shelf': np.array([0.55, 0.4, 0.25, 0.6]), 'path': np.array([0.15, 0.49, 0.88, 0.9]),
          'goal': np.array([0.0, 0.54, 0.09, 0.6])}


def world_position(env: ArmGrid, s) -> np.ndarray:
    x, y, z = s[0], s[1], s[2]
    mid_x = (env.size[0] - 1) / 2
    mid_y = (env.size[1] - 1) / 2
    return np.array([(y - mid_y) * CELL, (x - mid_x) * CELL, Z0 + CELL_Z * z])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def world_orientation(s) -> np.ndarray:
    if not s[3]:
        return DOWN
    tilt = np.array([0.0, -math.sin(TILT / 2), 0.0, math.cos(TILT / 2)])  # about world -y
    return quat_mul(tilt, DOWN)


class PandaScene:
    def __init__(self, task: str):
        self.env = ArmGrid(task)
        self.sim = PyBullet(render_mode='rgb_array')
        self.robot = Panda(self.sim, block_gripper=True, base_position=np.array([-0.6, 0.0, 0.0]))
        self.sim.create_plane(z_offset=-0.4)
        self.sim.create_table(length=1.1, width=0.7, height=0.4, x_offset=-0.3)
        self._markers = 0
        self._build_obstacle()
        self.robot.reset()

    def _box_from_cells(self, name, x, y, z0, z1, color, ghost=True):
        env = self.env
        lo = world_position(env, (x[0], y[0], 0))
        hi = world_position(env, (x[1], y[1], 0))
        centre = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (z0 + z1) / 2])
        half = np.array([abs(hi[0] - lo[0]) / 2 + CELL / 2, abs(hi[1] - lo[1]) / 2 + CELL / 2, (z1 - z0) / 2])
        self.sim.create_box(name, half, mass=0.0, position=centre, rgba_color=color, ghost=ghost)

    def _build_obstacle(self):
        spec = self.env.spec
        ob = spec.obstacle
        if spec.name == 'laptop':
            self._box_from_cells('laptop', ob.x, ob.y, 0.0, 0.015, COLORS['laptop'])
        elif spec.name == 'table':
            top = Z0 + CELL_Z * ob.z[1] + CELL_Z / 2
            self._box_from_cells('box', ob.x, ob.y, 0.0, top, COLORS['obstacle'])
        elif spec.name == 'cup':
            h = Z0 + CELL_Z * (self.env.size[2] - 1) + 0.03
            self._box_from_cells('shelf', ob.x, ob.y, h, h + 0.01, COLORS['shelf'])
        self.sim.create_sphere('goal', radius=0.015, mass=0.0, ghost=True,
                               position=world_position(self.env, self.env.goal), rgba_color=COLORS['goal'])

    def reach(self, s, iterations: int = 30) -> tuple[float, float]:
        """Move the arm to the pose of state s (kinematically). Returns (position error m, orientation error rad)."""
        pos, orn = world_position(self.env, s), world_orientation(s)
        err = self._solve(pos, orn, iterations)
        if err > 1e-3:  # stuck in a poor local solution from the previous pose: retry from the neutral pose
            self.robot.reset()
            self._solve(pos, orn, iterations)
        got = self.sim.get_link_orientation('panda', self.robot.ee_link)  # Panda.get_ee_orientation is broken in panda-gym 3.0.7
        dot = min(1.0, abs(float(np.dot(got, orn))))
        return float(np.linalg.norm(self.robot.get_ee_position() - pos)), 2 * math.acos(dot)

    def _solve(self, pos, orn, iterations) -> float:
        for _ in range(iterations):
            q = self.sim.inverse_kinematics('panda', self.robot.ee_link, pos, orn)
            self.robot.set_joint_angles(q)
            if np.linalg.norm(self.robot.get_ee_position() - pos) < 1e-4:
                break
        return float(np.linalg.norm(self.robot.get_ee_position() - pos))

    def mark(self, s, color) -> None:
        self._markers += 1
        self.sim.create_sphere(f'marker{self._markers}', radius=0.008, mass=0.0, ghost=True,
                               position=world_position(self.env, s), rgba_color=color)

    def frame(self) -> np.ndarray:
        return self.sim.render(width=480, height=360, target_position=np.array([0.0, 0.0, 0.05]), distance=0.9,
                               yaw=60, pitch=-35)

    def close(self) -> None:
        self.sim.close()


def check(tasks) -> None:
    for task in tasks:
        scene = PandaScene(task)
        errs = [scene.reach(s) for s in scene.env.states]
        pos = max(e[0] for e in errs)
        orn = max(e[1] for e in errs)
        print(f'{task:6s} {len(errs)} waypoints  max IK position error {pos * 1000:.2f} mm  '
              f'max orientation error {math.degrees(orn):.2f} deg')
        scene.close()


def parse_path(text: str) -> list[State]:
    return [tuple(int(c) for c in tok) for tok in text.split()]


def replay(runs_csv: Path, run_id: str, out: Optional[Path] = None) -> Path:
    from PIL import Image

    row = next(r for r in csv.DictReader(open(runs_csv)) if r['id'] == str(run_id))
    scene = PandaScene(row['task'])
    path = parse_path(row['path'])
    frames = []
    for s in path:
        scene.reach(s)
        scene.mark(s, COLORS['path'])
        frames.append(Image.fromarray(scene.frame()[..., :3].astype(np.uint8)))
    scene.close()
    out = out or runs_csv.parent.parent / 'videos' / f"{row['task']}_{row['agent']}_care{row['care']}_{run_id}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:] + [frames[-1]] * 5, duration=250, loop=0)
    print(f"{row['agent']} care={row['care']} pushes={row['shoves']} return={row['return']} -> {out}")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true', help='report IK error over every waypoint of each task')
    ap.add_argument('--task', nargs='+', default=list(TASKS), choices=list(TASKS))
    ap.add_argument('--replay', nargs=2, metavar=('RUNS_CSV', 'ID'))
    ap.add_argument('--out', type=Path)
    args = ap.parse_args(argv)
    if args.check:
        check(args.task)
    if args.replay:
        replay(Path(args.replay[0]), args.replay[1], args.out)
    if not (args.check or args.replay):
        ap.print_help()


if __name__ == '__main__':
    main()
