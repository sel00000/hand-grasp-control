"""Offscreen video of an episode (MuJoCo renderer -> ffmpeg) and still frames.
Needs MUJOCO_GL=egl (or osmesa) in the environment on a machine without a display."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np
from PIL import Image, ImageDraw


class Recorder:
    def __init__(self, world, path: Optional[str] = None, size=(960, 720), every: int = 1, fps: float = 25.0,
                 azimuth: float = 118.0, elevation: float = -18.0, distance: float = 0.78, follow: bool = False,
                 stills_dir: Optional[str] = None, still_every_s: float = 0.0):
        self.w = world
        self.size = size
        self.every = max(int(every), 1)
        self.fps = fps / self.every
        self.renderer = mujoco.Renderer(world.model, size[1], size[0])
        self.cam = mujoco.MjvCamera()
        self.cam.azimuth, self.cam.elevation, self.cam.distance = azimuth, elevation, distance
        self.follow = follow
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[2] = 0                   # the vendor model draws its collision shapes in group 2
        self.lookat = np.array([0.05, 0.03, world.sp.table_height + 0.09])   # pick and place spots both in view
        self.n = 0
        self.proc = None
        self.path = path
        self.stills_dir = Path(stills_dir) if stills_dir else None
        self.still_every_s = still_every_s
        self._next_still = 0.0
        self._last_phase = None
        if path:
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                raise RuntimeError("ffmpeg not found")
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.proc = subprocess.Popen(
                [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                 f"{size[0]}x{size[1]}", "-r", f"{self.fps}", "-i", "-", "-an", "-pix_fmt", "yuv420p",
                 "-vcodec", "libx264", "-crf", "23", str(path)], stdin=subprocess.PIPE)
        if self.stills_dir:
            self.stills_dir.mkdir(parents=True, exist_ok=True)

    def frame(self, label: str = "") -> np.ndarray:
        w = self.w
        if self.follow:
            hand = w.data.xpos[w.wrist_body] + np.array([0.0, 0.0, -0.10])
            goal = 0.5 * (hand + w.object_pos())
            self.lookat += 0.2 * (goal - self.lookat)
        self.cam.lookat[:] = self.lookat
        self.renderer.update_scene(w.data, self.cam, self.opt)
        img = self.renderer.render()
        if label:
            pil = Image.fromarray(img)
            ImageDraw.Draw(pil).text((12, 10), label, fill=(20, 20, 20))
            img = np.asarray(pil)
        return img

    def capture(self, runner) -> None:
        self.n += 1
        ps = runner.ps
        phase = ps.phase.value + ("/" + ps.sub if ps.sub else "")
        want_video = self.proc is not None and self.n % self.every == 0
        new_phase = phase != self._last_phase
        want_still = self.stills_dir is not None and (new_phase or (self.still_every_s > 0
                                                                   and self.w.time >= self._next_still))
        if not (want_video or want_still):
            return
        states = "".join(f.state.value[0] for f in runner.fingers)
        label = f"t={self.w.time:6.2f}s  {phase}  fingers[{states}]  scale={ps.scale:.2f}"
        img = self.frame(label)
        if want_video:
            self.proc.stdin.write(img.tobytes())
        if want_still:
            Image.fromarray(img).save(self.stills_dir / f"{self.w.time:07.2f}_{phase.replace('/', '-')}.png")
            self._next_still = self.w.time + self.still_every_s
        self._last_phase = phase

    def add_frame(self, label: str = "") -> None:
        """Append one frame to the video (for loops that are not driven by the Runner)."""
        if self.proc is not None:
            self.proc.stdin.write(self.frame(label).tobytes())

    def still(self, name: str, label: str = "") -> str:
        path = str((self.stills_dir or Path(".")) / name)
        Image.fromarray(self.frame(label)).save(path)
        return path

    def close(self) -> None:
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait(timeout=120)
            self.proc = None
        self.renderer.close()


def contact_sheet(stills_dir: str, out_path: str, cols: int = 4, width: int = 480,
                  keep=("P3_REACH", "P4_GRASP", "P5_SECURE-P5a", "P6_LIFT", "P7_CARRY", "P8_PLACE", "P9_RELEASE",
                        "DONE")) -> str:
    """Tile the first still of the chosen phases into one picture (reading order = time order)."""
    files = sorted(Path(stills_dir).glob("*.png"))
    picked = []
    for key in keep:
        hit = next((f for f in files if f.stem.split("_", 1)[1] == key), None)
        if hit is not None:
            picked.append(hit)
    if not picked:
        raise FileNotFoundError(f"no stills of the requested phases in {stills_dir}")
    tiles = []
    for f in picked:
        im = Image.open(f).convert("RGB")
        h = int(im.height * width / im.width)
        tiles.append(im.resize((width, h)))
    rows = (len(tiles) + cols - 1) // cols
    h = tiles[0].height
    sheet = Image.new("RGB", (cols * width, rows * h), (255, 255, 255))
    for k, im in enumerate(tiles):
        sheet.paste(im, ((k % cols) * width, (k // cols) * h))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path
