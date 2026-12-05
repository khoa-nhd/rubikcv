"""Stickerless cube renderer on moderngl with exact per-pixel label buffers.

Projection matches the OpenCV pinhole model: a cube point projecting to (u, v) with
`K @ (R p + t)` is rasterised into pixel (round(u), round(v)) of the returned arrays.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import moderngl
import numpy as np

from ...cube.blocks import Block, block_cubie_mask, block_rotation
from ...cube.geometry import COORD_TO_MESH, FACES, corner_points, sticker_corners, sticker_normals
from ...palette import COLORS_BGR
from ..synth import Pose
from . import shaders
from .mesh import capsule_mesh, cube_mesh, cubie_centers

SEG_CLASSES = "_#URFDLB"
VISIBLE_FRACTION = 0.3
BODY_RGB = (0x15, 0x15, 0x15)
RING_RGB = (40, 40, 44)
NEAR, FAR = 0.05, 100.0
CORNER_DEPTH_TOL = 0.3   # a corner is visible if nothing is nearer than this along its pixel
_MSAA = 4
_LAYOUT = ("3f 3f 1f 1f 1f", "in_pos", "in_nrm", "in_fid", "in_cubie", "in_kind")


@dataclass
class Capsule:
    a: np.ndarray
    b: np.ndarray
    radius: float
    rgb: tuple[int, int, int] = (220, 170, 140)


def _default_palette() -> dict[str, tuple[int, int, int]]:
    return {f: tuple(int(v) for v in bgr[::-1]) for f, bgr in COLORS_BGR.items()}


@dataclass
class Scene:
    light_dir: np.ndarray = field(default_factory=lambda: np.array([-0.2, -0.6, -0.75]))  # camera coords
    light_rgb: np.ndarray = field(default_factory=lambda: np.array([1.0, 1.0, 1.0]))
    ambient: float = 0.6
    specular: float = 0.5
    shininess: float = 40.0
    rim: float = 0.12
    seam_gap: float = 0.02
    bevel: float = 0.05
    palette: dict[str, tuple[int, int, int]] = field(default_factory=_default_palette)  # RGB
    logo: bool = True
    background: np.ndarray | None = None      # (H, W, 3) BGR
    hands: list[Capsule] = field(default_factory=list)
    body_rgb: tuple[int, int, int] = BODY_RGB  # plastic seen in the seams
    blur_pose: Pose | None = None
    blur_angle: float | None = None      # None = hold the start angle
    blur_samples: int = 1


@dataclass
class GLFrame:
    image: np.ndarray          # uint8 BGR
    seg: np.ndarray            # uint8, SEG_CLASSES
    facelet_id: np.ndarray     # int16, -1 = not a facelet
    corners2d: np.ndarray      # (8, 2)
    corner_visible: np.ndarray  # (8,) bool
    visible: np.ndarray        # (54,) bool
    coord: np.ndarray | None = None    # (H, W, 3) f32 body coords (edge 2), NaN off the cube
    label_R: np.ndarray | None = None  # (3, 3) body -> camera of the larger rigid part
    label_t: np.ndarray | None = None  # (3,), in mesh units (project COORD_TO_MESH * coord)


def _is_wide(moved: np.ndarray) -> bool:
    """The turning block is the larger rigid part (more of the 26 cubies than the static rest)."""
    return bool(np.sum(moved) > 13)


def gl_projection(K: np.ndarray, size: tuple[int, int], near: float = NEAR, far: float = FAR) -> np.ndarray:
    """OpenCV camera coords -> GL clip coords; pixel centres at integer (u, v), image rows top-down
    once the read-back buffer is flipped."""
    w, h = size
    fx, s, cx = K[0]
    fy, cy = K[1, 1], K[1, 2]
    return np.array([
        [2 * fx / w, 2 * s / w, 2 * (cx + 0.5) / w - 1, 0],
        [0, -2 * fy / h, 1 - 2 * (cy + 0.5) / h, 0],
        [0, 0, (far + near) / (far - near), -2 * far * near / (far - near)],
        [0, 0, 1, 0],
    ])


def _project(R, t, K, pts):
    cam = pts @ R.T + t
    uvw = cam @ K.T
    return uvw[..., :2] / uvw[..., 2:3], cam[..., 2]


def _interp_pose(p0: Pose, p1: Pose, s: float) -> Pose:
    rel = p1.R @ p0.R.T
    rv, _ = cv2.Rodrigues(rel)
    Rs, _ = cv2.Rodrigues(rv * s)
    return Pose(R=Rs @ p0.R, t=(1 - s) * p0.t + s * p1.t)


def _background(scene: Scene, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    if scene.background is not None:
        bg = scene.background
        if bg.shape[:2] != (h, w):
            bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_AREA)
        return bg.astype(np.float32)
    return _studio_background(w, h)


@lru_cache(maxsize=4)
def _studio_background(w: int, h: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = 150 + 50 * (0.6 * (1 - yy / h) + 0.4 * xx / w)
    bg = np.repeat(g[..., None], 3, axis=2)
    bg.flags.writeable = False
    return bg


class GLRenderer:
    def __init__(self, size: tuple[int, int]):
        self.size = (int(size[0]), int(size[1]))
        self.ctx = moderngl.create_standalone_context()
        self.prog = self.ctx.program(vertex_shader=shaders.VERTEX, fragment_shader=shaders.FRAGMENT)
        w, h = self.size
        self._label_tex = self.ctx.texture((w, h), 4, dtype="f4")
        self._label_depth = self.ctx.depth_texture((w, h))
        self._label_fbo = self.ctx.framebuffer([self._label_tex], self._label_depth)
        self._msaa_fbo = self.ctx.framebuffer(
            [self.ctx.renderbuffer((w, h), 4, samples=_MSAA)],
            self.ctx.depth_renderbuffer((w, h), samples=_MSAA))
        self._resolve_fbo = self.ctx.framebuffer([self.ctx.renderbuffer((w, h), 4)])
        self._cube_key = None
        self._cube_vao = None
        self._cubies = cubie_centers()

    # -- geometry -----------------------------------------------------------------------------
    def _vao(self, verts: np.ndarray, tris: np.ndarray):
        vbo = self.ctx.buffer(verts.tobytes())
        ibo = self.ctx.buffer(tris.tobytes())
        return self.ctx.vertex_array(self.prog, [(vbo, *_LAYOUT)], ibo), (vbo, ibo)

    def _cube(self, scene: Scene):
        key = (round(float(scene.seam_gap), 6), round(float(scene.bevel), 6))
        if key != self._cube_key:
            if self._cube_vao is not None:
                self._release(self._cube_vao)
            self._cube_vao = self._vao(*cube_mesh(*key))
            self._cube_key = key
        return self._cube_vao[0]

    @staticmethod
    def _release(vao_and_buffers):
        vao, bufs = vao_and_buffers
        vao.release()
        for b in bufs:
            b.release()

    # -- drawing ------------------------------------------------------------------------------
    def _set_uniforms(self, state: str, pose: Pose, K: np.ndarray, turn_R: np.ndarray,
                      moved: np.ndarray, scene: Scene):
        u = self.prog
        u["u_R"].write(pose.R.T.astype("f4").tobytes())  # GLSL mats are column-major
        u["u_t"].value = tuple(float(v) for v in pose.t)
        u["u_P"].write(gl_projection(K, self.size).T.astype("f4").tobytes())
        u["u_turn"].write(turn_R.T.astype("f4").tobytes())
        u["u_moved"].write(moved.astype("f4").tobytes())
        wide = _is_wide(moved)
        u["u_cbody"].write((turn_R if wide else np.eye(3)).astype("f4").tobytes())  # (turn^T) col-major
        cols = np.array([scene.palette[c] for c in state], np.float32) / 255.0
        u["u_fcol"].write(cols.tobytes())
        u["u_fseg"].write(np.array([2 + FACES.index(c) for c in state], np.float32).tobytes())
        ring = 4 if (scene.logo and state[4] == "U") else -1
        u["u_ring_fid"].value = ring
        u["u_body"].value = tuple(v / 255 for v in scene.body_rgb)
        u["u_ring"].value = tuple(v / 255 for v in RING_RGB)
        u["u_light_dir"].value = tuple(float(v) for v in scene.light_dir)
        u["u_light_rgb"].value = tuple(float(v) for v in scene.light_rgb)
        u["u_ambient"].value = float(scene.ambient)
        u["u_specular"].value = float(scene.specular)
        u["u_shininess"].value = float(scene.shininess)
        u["u_rim"].value = float(scene.rim)

    def _draw(self, fbo, mode: int, cube_vao, hands):
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        self.prog["u_mode"].value = mode
        cube_vao.render(moderngl.TRIANGLES)
        for (vao, _), rgb in hands:
            self.prog["u_hand"].value = tuple(v / 255 for v in rgb)
            vao.render(moderngl.TRIANGLES)

    def _turn(self, state_turn, angle):
        if state_turn is None:
            return np.eye(3), np.zeros(26)
        return block_rotation(state_turn, angle), block_cubie_mask(state_turn, self._cubies).astype(float)

    def render(self, state: str, pose: Pose, K: np.ndarray, turn: tuple[Block, float] | None,
               scene: Scene) -> GLFrame:
        w, h = self.size
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.CULL_FACE)
        cube_vao = self._cube(scene)
        hands = [(self._vao(*capsule_mesh(c.a, c.b, c.radius)), c.rgb) for c in scene.hands]
        try:
            block, angle0 = turn if turn is not None else (None, 0.0)
            n = max(1, int(scene.blur_samples))
            p_end = scene.blur_pose if scene.blur_pose is not None else pose
            a_end = angle0 if (turn is None or scene.blur_angle is None) else float(scene.blur_angle)
            bg = _background(scene, self.size)
            acc = np.zeros((h, w, 3), np.float32)
            mid = n // 2
            for k in range(n):
                s = k / (n - 1) if n > 1 else 0.0
                pk = _interp_pose(pose, p_end, s) if n > 1 else pose
                ak = (1 - s) * angle0 + s * a_end
                turn_R, moved = self._turn(block, ak)
                self._set_uniforms(state, pk, K, turn_R, moved, scene)
                self._draw(self._msaa_fbo, 0, cube_vao, hands)
                self.ctx.copy_framebuffer(self._resolve_fbo, self._msaa_fbo)
                rgba = np.frombuffer(self._resolve_fbo.read(components=4), np.uint8).reshape(h, w, 4)
                rgba = rgba[::-1].astype(np.float32)
                alpha = rgba[..., 3:4] / 255.0
                # MSAA resolve of a (0,0,0,0) clear is already premultiplied by coverage
                acc += rgba[..., 2::-1] + bg * (1 - alpha)           # RGB -> BGR, over background
                if k == mid:
                    label_pose, label_R, label_moved = pk, turn_R, moved
                    self._draw(self._label_fbo, 1, cube_vao, hands)
                    lab = np.frombuffer(self._label_fbo.read(components=4, dtype="f4"), np.float32)
                    lab = lab.reshape(h, w, 4)[::-1]
                    depth = np.frombuffer(self._label_depth.read(), np.float32).reshape(h, w)[::-1]
                    self._draw(self._label_fbo, 2, cube_vao, hands)
                    cd = np.frombuffer(self._label_fbo.read(components=4, dtype="f4"), np.float32)
                    cd = cd.reshape(h, w, 4)[::-1]
            image = np.clip(acc / n + 0.5, 0, 255).astype(np.uint8)
        finally:
            for vb in hands:
                self._release(vb[0])

        fid = (np.rint(lab[..., 0]) - 1).astype(np.int16)
        seg = np.rint(lab[..., 1]).astype(np.uint8)
        corners2d, cvis = self._corners(label_pose, K, depth)
        visible = self._visible(label_pose, K, label_R, label_moved, fid, scene)
        coord = np.where(((cd[..., 3] > 0.5) & (seg >= 1))[..., None], cd[..., :3], np.nan).astype(np.float32)
        wide = _is_wide(label_moved)
        return GLFrame(image=image, seg=seg, facelet_id=fid, corners2d=corners2d,
                       corner_visible=cvis, visible=visible, coord=coord,
                       label_R=label_pose.R @ label_R if wide else label_pose.R, label_t=label_pose.t)

    # -- labels -------------------------------------------------------------------------------
    def _corners(self, pose: Pose, K: np.ndarray, depth: np.ndarray):
        w, h = self.size
        uv, z = _project(pose.R, pose.t, K, corner_points())
        vis = np.zeros(8, bool)
        for k in range(8):
            x, y = np.rint(uv[k]).astype(int)
            if z[k] > NEAR and 0 <= x < w and 0 <= y < h:
                z_ndc = 2.0 * float(depth[y, x]) - 1.0
                zbuf = 2 * FAR * NEAR / ((FAR + NEAR) - z_ndc * (FAR - NEAR))
                vis[k] = zbuf >= z[k] - CORNER_DEPTH_TOL
        return uv, vis

    def _visible(self, pose: Pose, K: np.ndarray, turn_R: np.ndarray, moved: np.ndarray,
                 fid: np.ndarray, scene: Scene) -> np.ndarray:
        quads = sticker_corners(1.0 - scene.seam_gap)
        normals = sticker_normals()
        # stickers of moved cubies: cubie centre = sticker centre pulled in by half a cubie
        centres = quads.mean(axis=1) - 0.5 * normals
        cub_idx = np.array([int(np.argmin(np.abs(self._cubies - c).sum(1))) for c in centres])
        mv = moved[cub_idx] > 0.5
        quads = quads.copy()
        quads[mv] = quads[mv] @ turn_R.T
        uv, z = _project(pose.R, pose.t, K, quads)
        counts = np.bincount(fid[fid >= 0].ravel(), minlength=54)[:54]
        vis = np.zeros(54, bool)
        for i in range(54):
            if (z[i] <= NEAR).any():
                continue
            area = abs(cv2.contourArea(uv[i].astype(np.float32)))
            vis[i] = area > 0 and counts[i] >= VISIBLE_FRACTION * area
        return vis

    def release(self):
        self.ctx.release()
