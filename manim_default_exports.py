"""Typewriter effect, console helpers and the 3D scene, all drawing on a load_canva.Window."""
import math

import cv2
import numpy as np
import pygame


def typewrite(window, text, fontsize=64, pos="center", cps=12,
              hold=1.5, fade=0.5, color=(255, 255, 255),
              font_name="consolas,couriernew,dejavusansmono,monospace",
              cursor=True, blink=0.5):
    """Type `text` onto `window`, hold it, then fade out.

    window   : a load_canva.window.Window
    fontsize : text size in pixels
    pos      : "center" or an (x, y) tuple for the top-left of the text block
    cps      : characters typed per second
    hold     : seconds the full text stays on screen
    fade     : seconds to fade out (0 = just stop)
    cursor   : show a block cursor (solid while typing, blinking while holding)
    Supports multi-line text with "\\n". Each frame goes through window.capture().
    """
    fps = window.fps
    font = pygame.font.SysFont(font_name, fontsize)
    lines = text.split("\n")
    line_h = font.get_linesize()
    block_w = max(font.size(l)[0] for l in lines)
    block_h = line_h * len(lines)
    cursor_w = font.size("M")[0]

    if pos == "center":
        x0 = (window.width - block_w) // 2
        y0 = (window.height - block_h) // 2
    else:
        x0, y0 = pos

    def render(n_chars, brightness=1.0, cursor_on=False):
        window.clear()
        col = tuple(int(c * brightness) for c in color)
        shown = text[:n_chars].split("\n")
        for i, line in enumerate(shown):
            if line:
                window.screen.blit(font.render(line, True, col), (x0, y0 + i * line_h))
        if cursor and cursor_on:
            cx = x0 + font.size(shown[-1])[0]
            cy = y0 + (len(shown) - 1) * line_h
            pygame.draw.rect(window.screen, col,
                             (cx + 2, cy + int(line_h * 0.1), cursor_w // 2, int(line_h * 0.8)))
        window.capture()

    n = len(text)

    # 1. typing
    typing_frames = max(1, math.ceil(n / cps * fps))
    for f in range(typing_frames):
        k = n if f == typing_frames - 1 else int((f + 1) / fps * cps)
        render(k, cursor_on=True)

    # 2. hold (cursor blinks)
    for f in range(round(hold * fps)):
        render(n, cursor_on=int(f / fps / blink) % 2 == 0)

    # 3. fade out
    fade_frames = round(fade * fps)
    for f in range(fade_frames):
        render(n, brightness=1 - (f + 1) / fade_frames)


def print_colored(text, color="white"):
    """Print text to the console in a given color."""
    colors = {
        "red": "\033[91m",
        "green": "\033[92m",
        "yellow": "\033[93m",
        "blue": "\033[94m",
        "magenta": "\033[95m",
        "cyan": "\033[96m",
        "white": "\033[97m",
        "reset": "\033[0m",
    }
    color_code = colors.get(color.lower(), colors["white"])
    print(f"{color_code}{text}{colors['reset']}")

#  3D scene: a camera orbiting the origin, drawing wireframe objects
#  (axes, curves, surfaces, points, labels, image planes) on a Window.
#  World coordinates are right-handed with z pointing UP.
class Scene3D:
    """
    Camera angles (degrees), like Manim's ThreeDScene:
        phi   = angle down from the +z axis  (0 = looking straight down = flat 2D view)
        theta = rotation around the z axis   (-90 with phi=0 gives the usual x-right, y-up view)
    """

    def __init__(self, window, phi=0.0, theta=-90.0, distance=14.0,
                 unit_px=60.0, perspective=True):
        self.win = window
        self.phi, self.theta, self.distance = phi, theta, distance
        self.focal = unit_px * distance          # fixed, so changing `distance` zooms
        self.perspective = perspective
        self.objects = []
        self.font = pygame.font.SysFont("consolas,couriernew,dejavusansmono,monospace", 22)

    # camera & projection
    def _camera(self):
        ph = math.radians(min(max(self.phi, 1e-3), 179.999))
        th = math.radians(self.theta)
        C = self.distance * np.array([math.sin(ph) * math.cos(th),
                                      math.sin(ph) * math.sin(th),
                                      math.cos(ph)])
        f = -C / np.linalg.norm(C)                 # forward (towards the origin)
        r = np.cross(f, (0.0, 0.0, 1.0))
        r /= np.linalg.norm(r)                     # right
        u = np.cross(r, f)                         # up
        return C, r, u, f

    def project(self, P):
        """World points (N,3) -> screen pixels (N,2) and camera depth (N,)."""
        P = np.atleast_2d(np.asarray(P, dtype=float))
        C, r, u, f = self._camera()
        d = P - C
        xc, yc, zc = d @ r, d @ u, d @ f
        if self.perspective:
            s = self.focal / np.maximum(zc, 1e-6)
        else:
            s = np.full_like(zc, self.focal / self.distance)
        sx = self.win.width / 2 + xc * s
        sy = self.win.height / 2 - yc * s
        return np.stack([sx, sy], axis=1), zc

    # adding objects
    def _add(self, **obj):
        self.objects.append(obj)
        return obj

    def remove(self, obj):
        self.objects.remove(obj)

    def clear_objects(self):
        self.objects.clear()

    def add_polyline(self, points, color=(255, 255, 255), width=2):
        return self._add(kind="lines", lines=[np.asarray(points, float)], color=color, width=width)

    def add_axes(self, length=5, ticks=True, labels=True):
        specs = [((1, 0, 0), (235, 90, 90), "x", (0, 1, 0)),
                 ((0, 1, 0), (110, 225, 110), "y", (1, 0, 0)),
                 ((0, 0, 1), (100, 160, 255), "z", (1, 0, 0))]
        for axis, col, name, tdir in specs:
            a, t = np.array(axis, float), np.array(tdir, float)
            self._add(kind="lines", lines=[np.array([-a * length, a * length])], color=col, width=2)
            if ticks:
                marks = [np.array([a * k - t * 0.08, a * k + t * 0.08])
                         for k in range(-int(length), int(length) + 1) if k != 0]
                self._add(kind="lines", lines=marks, color=col, width=1)
            if labels:
                self._add(kind="label", pos=a * (length + 0.4), text=name, color=col)

    def add_curve(self, func, t_range, n=300, color=(255, 220, 80), width=3):
        """func(t) -> (x, y, z) using numpy ops, e.g. lambda t: (t, t**2, 0*t)."""
        t = np.linspace(*t_range, n)
        x, y, z = np.broadcast_arrays(*func(t), t)[:3]
        return self._add(kind="lines", lines=[np.stack([x, y, z], 1)], color=color, width=width)

    def add_surface(self, func, x_range, y_range, n=24, color=(90, 170, 255), width=1):
        """func(x, y) -> z using numpy ops, e.g. lambda x, y: x**2 + y**2. Drawn as a wireframe."""
        X, Y = np.meshgrid(np.linspace(*x_range, n), np.linspace(*y_range, n), indexing="ij")
        Z = np.broadcast_to(func(X, Y), X.shape)
        lines = [np.stack([X[i], Y[i], Z[i]], 1) for i in range(n)]
        lines += [np.stack([X[:, j], Y[:, j], Z[:, j]], 1) for j in range(n)]
        return self._add(kind="lines", lines=lines, color=color, width=width)

    def add_points(self, points, color=(255, 255, 255), radius=6):
        return self._add(kind="points", pts=np.atleast_2d(np.asarray(points, float)),
                         color=color, radius=radius)

    def add_label(self, text, pos, color=(255, 255, 255)):
        return self._add(kind="label", pos=np.asarray(pos, float), text=text, color=color)

    def add_image(self, image, corners):
        """Pin an image onto a flat quad in 3D.
        image   : file path, pygame.Surface, or BGR numpy array
        corners : 4 world points in order top-left, top-right, bottom-right, bottom-left"""
        if isinstance(image, str):
            image = pygame.image.load(image)
        elif isinstance(image, np.ndarray):
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
        surf = pygame.Surface(image.get_size(), pygame.SRCALPHA)
        surf.blit(image, (0, 0))
        rgb = np.ascontiguousarray(pygame.surfarray.array3d(surf).swapaxes(0, 1))
        alpha = np.ascontiguousarray(pygame.surfarray.array_alpha(surf).swapaxes(0, 1))
        return self._add(kind="image", rgb=rgb, alpha=alpha, corners=np.asarray(corners, float))

    # drawing
    def _draw_lines(self, o):
        for P in o["lines"]:
            xy, z = self.project(P)
            idx = np.flatnonzero(z > 0.1)                       # drop points behind the camera
            if idx.size < 2:
                continue
            for run in np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1):
                if len(run) >= 2:
                    pts = np.clip(xy[run], -20000, 20000).tolist()
                    if o["width"] == 1:
                        pygame.draw.aalines(self.win.screen, o["color"], False, pts)
                    else:
                        pygame.draw.lines(self.win.screen, o["color"], False, pts, o["width"])

    def _draw_image(self, o):
        xy, z = self.project(o["corners"])
        if (z <= 0.1).any():
            return
        W, H = self.win.width, self.win.height
        x0, y0 = np.maximum(np.floor(xy.min(0)).astype(int) - 2, 0)
        x1, y1 = np.minimum(np.ceil(xy.max(0)).astype(int) + 2, [W, H])
        if x1 <= x0 or y1 <= y0:
            return
        h, w = o["rgb"].shape[:2]
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        M = cv2.getPerspectiveTransform(src, xy.astype(np.float32))
        M = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ M      # warp only the region it covers
        size = (int(x1 - x0), int(y1 - y0))
        rgb = cv2.warpPerspective(o["rgb"], M, size, flags=cv2.INTER_LINEAR)
        a = cv2.warpPerspective(o["alpha"], M, size, flags=cv2.INTER_LINEAR)
        a = a[..., None].astype(np.float32) / 255.0
        view = pygame.surfarray.pixels3d(self.win.screen).swapaxes(0, 1)   # (H, W, 3), live view
        roi = view[y0:y1, x0:x1]
        roi[:] = (rgb * a + roi * (1 - a)).astype(np.uint8)
        del roi, view                                                   # release the surface lock

    def render(self):
        """Draw every object from the current camera onto the window (no capture)."""
        self.win.clear()
        for o in self.objects:
            k = o["kind"]
            if k == "lines":
                self._draw_lines(o)
            elif k == "image":
                self._draw_image(o)
            elif k == "points":
                xy, z = self.project(o["pts"])
                for (x, y), zz in zip(xy, z):
                    if zz > 0.1:
                        pygame.draw.circle(self.win.screen, o["color"], (int(x), int(y)), o["radius"])
            elif k == "label":
                xy, z = self.project(o["pos"])
                if z[0] > 0.1:
                    s = self.font.render(o["text"], True, o["color"])
                    self.win.screen.blit(s, s.get_rect(center=(int(xy[0, 0]), int(xy[0, 1]))))

    # animation (each frame: render + capture)
    def hold(self, seconds=1.0):
        for _ in range(max(1, round(seconds * self.win.fps))):
            self.render()
            self.win.capture()

    def move_camera(self, phi=None, theta=None, distance=None, seconds=2.0):
        """Smoothly move the camera to new angles / distance."""
        start = (self.phi, self.theta, self.distance)
        end = (self.phi if phi is None else phi,
               self.theta if theta is None else theta,
               self.distance if distance is None else distance)
        n = max(1, round(seconds * self.win.fps))
        for i in range(1, n + 1):
            t = i / n
            t = t * t * (3 - 2 * t)                                   # smoothstep easing
            self.phi, self.theta, self.distance = (s + (e - s) * t for s, e in zip(start, end))
            self.render()
            self.win.capture()

    def orbit(self, degrees=360, seconds=6.0):
        """Spin the camera around the z axis at constant speed."""
        n = max(1, round(seconds * self.win.fps))
        t0 = self.theta
        for i in range(1, n + 1):
            self.theta = t0 + degrees * i / n
            self.render()
            self.win.capture()