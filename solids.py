"""
solids.py - solid, translucent spheres for Scene3D, with the intersection coloured on its own.

SolidScene extends Scene3D (typewriter.py). New pieces:
    scene.add_sphere(name, center, radius, color, alpha)   shaded translucent sphere
    scene.lens_on / lens_color                              parts of each sphere that lie inside the
                                                            other sphere take ONE shared lens colour
    scene.show_axis() / show_ring() / show_cap_height()     d-line, intersection circle, cap height h
    scene.show_ball(r) / show_shell()                       wire ball of radius r, shell of radius d
    scene.show_readout(pos)                                 live "d = ..   V(d) = .." text
    OrbitAround(sphere, centre, axis, degrees)              action: move a sphere round another in 3D
    MonteCarlo(scene)                                       random sphere pairs + running average

Spheres are plain objects, so you animate them with eqtools.Set, e.g. Set(B, "center", (1.2, 0, 0)).
"""
import math

import numpy as np
import pygame
from pygame import gfxdraw

from manim_default_exports import Scene3D


def lens_volume(d):
    """Volume of the intersection of two unit spheres whose centres are d apart."""
    return math.pi * (4 + d) * (2 - d) ** 2 / 12 if 0 <= d <= 2 else 0.0


def _unit_mesh(n_lat, n_lon):
    lat = np.linspace(-math.pi / 2, math.pi / 2, n_lat + 1)
    lon = np.linspace(0, 2 * math.pi, n_lon, endpoint=False)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    V = np.stack([np.cos(LA) * np.cos(LO), np.cos(LA) * np.sin(LO), np.sin(LA)], -1).reshape(-1, 3)
    idx = np.arange((n_lat + 1) * n_lon).reshape(n_lat + 1, n_lon)
    nxt = (np.arange(n_lon) + 1) % n_lon
    Q = np.stack([idx[:-1, :], idx[:-1, nxt], idx[1:, nxt], idx[1:, :]], -1).reshape(-1, 4)
    C = V[Q].mean(1)
    C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-9)
    return V, Q, C


class Sphere:
    def __init__(self, center, radius, color, alpha):
        self.center = np.array(center, float)
        self.radius = float(radius)
        self.color, self.alpha, self.visible = tuple(color), alpha, True


class SolidScene(Scene3D):
    def __init__(self, window, center=None, mesh=(28, 56), **kw):
        super().__init__(window, **kw)
        self.center = np.array(center if center is not None else (window.width / 2, window.height / 2), float)
        self.spheres, self.dynamic = {}, []
        self.lens_on, self.lens_color, self.lens_alpha = False, (255, 190, 70), 0.88
        L = np.array((0.45, -0.55, 0.7))
        self.light = L / np.linalg.norm(L)
        self._mesh = _unit_mesh(*mesh)

    #  projection about a shifted screen centre
    def project(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        C, r, u, f = self._camera()
        d = P - C
        xc, yc, zc = d @ r, d @ u, d @ f
        s = self.focal / np.maximum(zc, 1e-6) if self.perspective else np.full_like(zc, self.focal / self.distance)
        return np.stack([self.center[0] + xc * s, self.center[1] - yc * s], 1), zc

    #  spheres
    def add_sphere(self, name, center=(0, 0, 0), radius=1.0, color=(95, 160, 255), alpha=0.38):
        self.spheres[name] = Sphere(center, radius, color, alpha)
        return self.spheres[name]

    def centre_distance(self, a="A", b="B"):
        return float(np.linalg.norm(self.spheres[a].center - self.spheres[b].center))

    def render(self):
        super().render()                       # clear + wire objects (axes, curves ...)
        self._draw_solids()
        for fn in list(self.dynamic):
            fn(self)

    def _draw_solids(self):
        sps = [s for s in self.spheres.values() if s.visible]
        if not sps:
            return
        V0, Q, C0 = self._mesh
        _, cr, cu, cf = self._camera()                  # light stays fixed relative to the camera
        L = -0.6 * cf + 0.55 * cu - 0.35 * cr
        shade = 0.4 + 0.6 * np.clip(C0 @ (L / np.linalg.norm(L)), 0, 1)
        P_, C_, A_, D_, L_ = [], [], [], [], []
        for s in sps:
            xy, z = self.project(s.center + s.radius * V0)
            qz = z[Q]
            col = np.array(s.color, float)[None, :] * shade[:, None]
            alp = np.full(len(Q), s.alpha)
            inside = np.zeros(len(Q), bool)
            if self.lens_on and len(sps) > 1:           # parts of this surface inside any other sphere
                qc = s.center + s.radius * C0
                for o in sps:
                    if o is not s:
                        inside |= np.linalg.norm(qc - o.center, axis=1) < o.radius
                col[inside] = np.array(self.lens_color, float)[None, :] * shade[inside, None]
                alp[inside] = self.lens_alpha
            keep = (qz > 0.2).all(1)
            P_.append(xy[Q][keep]); C_.append(col[keep]); A_.append(alp[keep]); D_.append(qz.mean(1)[keep]); L_.append(inside[keep])
        P, C, A, D, LN = (np.concatenate(x) for x in (P_, C_, A_, D_, L_))
        order = np.argsort(-D)                          # far to near
        order = np.concatenate([order[~LN[order]], order[LN[order]]])   # lens last: it always shows its own colour
        P = np.clip(P, -3000, 3000).astype(int).tolist()
        C = np.clip(C, 0, 255).astype(int).tolist()
        A = (A * 255).astype(int).tolist()
        scr = self.win.screen
        for k in order.tolist():
            gfxdraw.filled_polygon(scr, P[k], (C[k][0], C[k][1], C[k][2], A[k]))

    #  helpers for overlays
    def _line(self, pts, color, width=2):
        self._draw_lines({"lines": [np.asarray(pts, float)], "color": color, "width": width})

    def _label(self, text, pos, color):
        xy, z = self.project(pos)
        if z[0] > 0.1:
            s = self.font.render(text, True, color)
            self.win.screen.blit(s, s.get_rect(center=(int(xy[0, 0]), int(xy[0, 1]))))

    def _axis_vec(self, a="A", b="B"):
        A, B = self.spheres[a], self.spheres[b]
        v = B.center - A.center
        d = float(np.linalg.norm(v))
        return A, B, d, (v / d if d > 1e-6 else np.array([1.0, 0, 0]))

    def hide(self, fn):
        if fn in self.dynamic:
            self.dynamic.remove(fn)

    def show_axis(self, color=(70, 225, 205), label="d"):
        """The line joining the two centres, labelled d."""
        def fn(sc):
            A, B, d, u = sc._axis_vec()
            sc._line([A.center, B.center], color, 3)
            sc._label(label, (A.center + B.center) / 2 + np.array([0, 0, -0.3]), color)
        self.dynamic.append(fn)
        return fn

    def show_ring(self, color=(245, 247, 250)):
        """The circle where the two surfaces meet (lies in the plane halfway between the centres)."""
        def fn(sc):
            A, B, d, u = sc._axis_vec()
            if not 1e-3 < d < 2:
                return
            e1 = np.cross(u, (0, 0, 1.0))
            if np.linalg.norm(e1) < 1e-6:
                e1 = np.cross(u, (0, 1.0, 0))
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(u, e1)
            t = np.linspace(0, 2 * math.pi, 80)
            r = math.sqrt(1 - (d / 2) ** 2)
            c = A.center + u * d / 2
            sc._line(c + r * (np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2)), color, 3)
        self.dynamic.append(fn)
        return fn

    def show_cap_height(self, color=(255, 112, 112), label="h"):
        """The height h of the cap: from the flat circle out to the surface of A."""
        def fn(sc):
            A, B, d, u = sc._axis_vec()
            if not 1e-3 < d < 2:
                return
            p0, p1 = A.center + u * d / 2, A.center + u * 1.0
            sc._line([p0, p1], color, 5)
            sc._label(label, (p0 + p1) / 2 + np.array([0, 0, 0.3]), color)
        self.dynamic.append(fn)
        return fn

    def _wire(self, c, r, color, n=7, width=1):
        t = np.linspace(0, 2 * math.pi, 64)
        for lat in np.linspace(-math.pi / 2, math.pi / 2, n + 2)[1:-1]:
            self._line(c + r * np.stack([math.cos(lat) * np.cos(t), math.cos(lat) * np.sin(t), math.sin(lat) + 0 * t], 1), color, width)
        for lon in np.linspace(0, math.pi, n, endpoint=False):
            self._line(c + r * np.stack([np.cos(t) * math.cos(lon), np.cos(t) * math.sin(lon), np.sin(t)], 1), color, width)

    def show_ball(self, radius=2.0, color=(90, 96, 120), around="A"):
        """Wire ball: the region where B's centre can be if the spheres are to intersect."""
        fn = lambda sc: sc._wire(sc.spheres[around].center, radius, color)
        self.dynamic.append(fn)
        return fn

    def show_shell(self, color=(70, 225, 205)):
        """Wire shell of radius d around A: all positions with the same centre distance."""
        fn = lambda sc: sc._wire(sc.spheres["A"].center, max(sc.centre_distance(), 1e-3), color, n=6, width=2)
        self.dynamic.append(fn)
        return fn

    def show_readout(self, pos, d_color=(70, 225, 205), v_color=(255, 190, 70)):
        font = pygame.font.SysFont("dejavusans,arial,helvetica,sans", 26)

        def fn(sc):
            d = sc.centre_distance()
            a = font.render(f"d = {d:4.2f}", True, d_color)
            b = font.render(f"V(d) = {lens_volume(d):5.3f}", True, v_color)
            sc.win.screen.blit(a, pos)
            sc.win.screen.blit(b, (pos[0] + a.get_width() + 28, pos[1]))
        self.dynamic.append(fn)
        return fn


class OrbitAround:
    """Action: rotate `sphere` about `axis` through `centre` (a point or another sphere)."""

    def __init__(self, sphere, centre, axis=(0, 0, 1), degrees=360):
        self.s, self.c, self.deg = sphere, centre, degrees
        k = np.asarray(axis, float)
        self.k = k / np.linalg.norm(k)

    def _c(self):
        return np.asarray(getattr(self.c, "center", self.c), float)

    def begin(self, st):
        self.rel = self.s.center - self._c()

    def step(self, st, e):
        th = math.radians(self.deg) * e
        v, k = self.rel, self.k
        self.s.center = self._c() + v * math.cos(th) + np.cross(k, v) * math.sin(th) + k * (k @ v) * (1 - math.cos(th))

    def end(self, st):
        pass


class MonteCarlo:
    """Random sphere pairs: B's centre drawn uniformly from the ball of radius 2 around A.
    Animate `n` (e.g. Set(mc, "n", 4000)); it draws the samples and the running mean of V."""

    def __init__(self, scene, total=4000, seed=7, color=(184, 140, 255), v_color=(255, 190, 70)):
        rng = np.random.default_rng(seed)
        g = rng.normal(size=(total, 3))
        g /= np.linalg.norm(g, axis=1, keepdims=True)
        self.pts = g * (2 * rng.random(total) ** (1 / 3))[:, None]
        self.vols = np.array([lens_volume(r) for r in np.linalg.norm(self.pts, axis=1)])
        self.mean = np.cumsum(self.vols) / np.arange(1, total + 1)
        self.n, self.scene, self.color, self.v_color = 0.0, scene, color, v_color
        self.font = pygame.font.SysFont("dejavusans,arial,helvetica,sans", 24)
        scene.dynamic.append(self.draw)

    def draw(self, sc):
        k = int(self.n)
        if k < 1:
            return
        xy, z = sc.project(self.pts[:k])
        xs, ys = xy[:, 0].astype(int), xy[:, 1].astype(int)
        ok = (z > 0.1) & (xs >= 0) & (xs < sc.win.width - 1) & (ys >= 0) & (ys < sc.win.height)
        px = pygame.surfarray.pixels3d(sc.win.screen)         # vectorised: thousands of dots per frame
        px[xs[ok], ys[ok]] = self.color
        px[xs[ok] + 1, ys[ok]] = self.color
        del px
        if k <= 60:                                   # B hops to each sampled position at first
            sc.spheres["B"].center = self.pts[k - 1].copy()
        txt = self.font.render(f"samples = {k:4d}    mean V = {self.mean[k - 1]:6.4f}", True, self.v_color)
        sc.win.screen.blit(txt, (sc.win.width - txt.get_width() - 40, sc.win.height - 50))