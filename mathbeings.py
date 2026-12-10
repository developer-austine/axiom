"""
mathbeings.py - animated characters that ARE mathematical symbols.

Each character's body is the glyph itself, drawn as glowing neon strokes, with eyes and
expressions built into the shape of the symbol:

    "pi"       pi      the crossbar is the brow: it bends into a frown, grin or raised brow
    "e"        e       one big eye in the bowl; the gap in the glyph is its mouth
    "i"        i       the dot is the eye; the stem is a dashed, flickering "imaginary" axis
    "sigma"    Sigma   the two bars are jaws that open and chomp; the eye sits inside
    "integral" int     a flowing S whose hook is the eye (the sign is a wave)
    "infinity" inf     two lobes, one eye in each
    "delta"    Delta   a triangle with a single eye at its centre

They share the Creature API (emote, look_at, say, think, hop, turn, move_to, wait, link ...).

    from mathbeings import MathBeing
    pi = MathBeing(win, "pi", pos=(400, 400), scale=140)
    pi.say("C / d = pi")
"""
import math

import numpy as np
import pygame

from anim_creature import Creature

SS = 3  # supersampling factor for smooth edges

KINDS = ("pi", "e", "i", "sigma", "integral", "infinity", "delta")
ALIASES = {"π": "pi", "Σ": "sigma", "∑": "sigma", "∫": "integral", "∞": "infinity",
           "Δ": "delta", "∆": "delta", "sum": "sigma", "inf": "infinity", "euler": "e",
           "imaginary": "i"}

COLORS = {                       # deliberately not blue
    "pi":       (255, 190, 70),  # amber
    "e":        (110, 235, 140), # green
    "i":        (184, 140, 255), # violet
    "sigma":    (255, 105, 105), # coral
    "integral": (70, 225, 205),  # teal
    "infinity": (255, 115, 215), # magenta
    "delta":    (225, 235, 245), # silver
}
EYE_LOCAL = {"pi": (0, -0.1), "e": (0, -0.27), "i": (0, -0.65), "sigma": (0.24, -0.4),
             "integral": (0.5, -0.76), "infinity": (0, 0), "delta": (0, 0.3)}
HEAD_LOCAL = {"pi": (0, -0.8), "e": (0, -0.85), "i": (0, -1.0), "sigma": (0, -1.0),
              "integral": (0.3, -1.05), "infinity": (0, -0.5), "delta": (0, -0.95)}


def _spline(ctrl, n=10):
    """Smooth curve through control points (Catmull-Rom)."""
    P = np.asarray(ctrl, float)
    P = np.vstack([P[0], P, P[-1]])
    out = []
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2][None])
    return np.vstack(out)


def _rot(p, c, a):
    d = np.asarray(p, float) - c
    ca, sa = math.cos(a), math.sin(a)
    return c + np.stack([d[..., 0] * ca - d[..., 1] * sa, d[..., 0] * sa + d[..., 1] * ca], -1)


class MathBeing(Creature):
    def __init__(self, window, kind="pi", pos=None, scale=130, color=None,
                 expression="neutral", **kw):
        kind = ALIASES.get(kind, ALIASES.get(str(kind).lower(), str(kind).lower()))
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        super().__init__(window, pos=pos, scale=scale, palette=dict(body=color or COLORS[kind]),
                         expression=expression, **kw)
        self.kind = kind
        self.eye_local = EYE_LOCAL[kind]
        self.head_local = HEAD_LOCAL[kind]
        self.font = pygame.font.SysFont("dejavusans,arial,helvetica,sans", max(18, int(scale * 0.2)))
        self._flicker = 1.0

    # ---------------------------------------------------------------- helpers
    def _T(self, pts):
        p = np.array(pts, float).reshape(-1, 2)
        k = 1 + 0.08 * (self.params["perk"] - 0.6)          # perk stretches, droop shrinks
        p[:, 1] = 0.95 + (p[:, 1] - 0.95) * k
        return super()._T(p)

    def _open(self):
        o = self.params["open"]
        if self.talking:
            o = max(o, 0.5 * abs(math.sin(self.t * 9)))
        return o

    def _tween(self, key, value, seconds):
        start = self.params[key]
        self._run(seconds, lambda t: self.params.__setitem__(key, start + (value - start) * (t * t * (3 - 2 * t))))

    def chomp(self, times=2, seconds=0.18):
        """Open and close the mouth / jaws (works on e and sigma)."""
        for _ in range(times):
            self._tween("open", 1.0, seconds)
            self._tween("open", 0.0, seconds)

    # ---------------------------------------------------------------- glyph models
    # each returns (strokes, eyes); stroke = dict(pts, w, closed); eye = (cx, cy, rx, ry, brow_gap)
    def _m_pi(self):
        P = self.params
        u = np.linspace(-1, 1, 25)
        side = np.where(u < 0, P["brow_l"], P["brow_r"])
        y = -0.62 + side * 0.16 * (1 - np.abs(u)) - 0.16 * P["brow_raise"] - 0.12 * P["smile"] * u ** 2
        bar = np.stack([0.8 * u, y], 1)
        left = _spline([(-0.42, -0.6), (-0.45, 0.0), (-0.5, 0.5), (-0.52, 0.86)])
        right = _spline([(0.42, -0.6), (0.42, 0.2), (0.5, 0.62), (0.74, 0.84)])
        strokes = [dict(pts=bar, w=0.14), dict(pts=left, w=0.14), dict(pts=right, w=0.14)]
        eyes = [(-0.16, -0.1, 0.13, 0.19, None), (0.16, -0.1, 0.13, 0.19, None)]
        return strokes, eyes

    def _m_e(self):
        P = self.params
        end = 14 + 52 * self._open() - 8 * P["smile"]
        a = np.radians(np.linspace(0, -(360 - end), 70))
        cy = 0.05
        arc = np.stack([0.68 * np.cos(a), cy + 0.8 * np.sin(a)], 1)
        bar = np.array([[-0.68, cy], [0.68, cy]])
        strokes = [dict(pts=arc, w=0.14), dict(pts=bar, w=0.14)]
        return strokes, [(0, -0.27, 0.26, 0.2, 0.08)]

    def _m_i(self):
        t = self.t
        self._flicker = 0.9 + 0.1 * math.sin(2 * math.pi * t / 1.3) * math.sin(2 * math.pi * t / 3.1 + 1)
        period, dash, y0, y1 = 0.26, 0.04, -0.12, 0.9
        offset = (t * 0.12) % period
        strokes = []
        for y in np.arange(y0 - period, y1 + period, period) - offset:
            a, b = max(y, y0), min(y + dash, y1)
            if b - a > 0.02:
                strokes.append(dict(pts=np.array([[0, a], [0, b]]), w=0.15))
        for k in range(10):                                    # rotating dashed ring around the eye
            a0 = math.radians(k * 36 + t * 30)
            ang = a0 + np.radians(np.linspace(0, 16, 5))
            ring = np.stack([0.42 * np.cos(ang), -0.65 + 0.42 * np.sin(ang)], 1)
            strokes.append(dict(pts=ring, w=0.04))
        return strokes, [(0, -0.65, 0.3, 0.3, 0.2)]

    def _m_sigma(self):
        o = self._open()
        v = np.array([0.12, 0.0])
        psi = math.radians(-1 + 18 * o)
        upper = _rot([(0.7, -0.9), (-0.7, -0.9), v], v, psi)
        lower = _rot([v, (-0.7, 0.9), (0.7, 0.9)], v, -psi)
        eye_c = _rot([(0.24, -0.4)], v, psi)[0]
        strokes = [dict(pts=upper, w=0.14), dict(pts=lower, w=0.14)]
        return strokes, [(eye_c[0], eye_c[1], 0.23, 0.2, 0.06)]

    def _m_integral(self):
        P = self.params
        ctrl = np.array([(0.50, -0.76), (0.40, -0.93), (0.25, -0.92), (0.17, -0.70), (0.09, -0.25),
                         (0.0, 0.2), (-0.09, 0.66), (-0.2, 0.92), (-0.36, 0.94), (-0.48, 0.78)])
        ctrl[-1, 1] -= 0.14 * P["smile"]
        pts = _spline(ctrl, 9)
        s = np.linspace(0, 1, len(pts))
        pts[:, 0] += 0.03 * np.sin(2 * math.pi * (0.5 * self.t - 1.5 * s))
        end = pts[-1]
        strokes = [dict(pts=pts, w=0.12),
                   dict(pts=np.array([end, end + [0.001, 0]]), w=0.2)]
        return strokes, [(pts[0, 0] - 0.02, pts[0, 1] + 0.04, 0.19, 0.19, 0.08)]

    def _m_infinity(self):
        P = self.params
        t = np.linspace(0, 2 * math.pi, 90, endpoint=False)
        den = 1 + np.sin(t) ** 2
        x = 0.95 * np.cos(t) / den
        y = 0.95 * np.sin(t) * np.cos(t) / den - P["smile"] * 0.2 * (x / 0.95) ** 2
        strokes = [dict(pts=np.stack([x, y], 1), w=0.12, closed=True)]
        return strokes, [(-0.56, 0, 0.25, 0.2, 0.26), (0.56, 0, 0.25, 0.2, 0.26)]

    def _m_delta(self):
        tri = np.array([(0, -0.88), (0.9, 0.72), (-0.9, 0.72)])
        return [dict(pts=tri, w=0.14, closed=True)], [(-0.27, 0.3, 0.17, 0.19, 0.08), (0.27, 0.3, 0.17, 0.19, 0.08)]

    # ---------------------------------------------------------------- rendering
    def _brows(self, eyes, e):
        P, out = self.params, []
        for cx, cy, rx, ry, gap in eyes:
            if gap is None:
                continue
            cyb = cy - ry * e - gap - 0.12 * P["brow_raise"]
            hl = rx * 0.9
            u = np.linspace(-1, 1, 9)
            if len(eyes) == 2:
                sx = -1 if cx < 0 else 1
                ang = (P["brow_l"] if sx < 0 else P["brow_r"]) * 0.45
                bx = cx - sx * u * hl * math.cos(ang)
                by = cyb + u * hl * math.sin(ang) - 0.03 * np.sin(np.pi * (u + 1) / 2)
            else:
                bx = cx + u * hl * 1.1
                tilt = np.where(u < 0, P["brow_l"], P["brow_r"])
                by = cyb + tilt * 0.10 * (1 - np.abs(u)) - 0.03 * np.sin(np.pi * (u + 1) / 2)
            out.append(dict(pts=np.stack([bx, by], 1), w=0.05))
        return out

    def draw(self):
        S, P, pal, win = self.scale, self.params, self.pal, self.win
        self._flicker = 1.0
        strokes, eyes = getattr(self, "_m_" + self.kind)()
        e = max(0.06, P["eye_open"] * (1 - 0.94 * self._blink))
        strokes = strokes + self._brows(eyes, e)

        gl = self.gaze.copy()
        gl[0] *= 1 if self.fx >= 0 else -1
        ax = abs(self.fx)
        body = pal["body"]

        # to pixels
        lines = [(self._T(s["pts"]), max(1.0, s["w"] * S), s.get("closed", False)) for s in strokes]
        eye_px = []
        for cx, cy, rx, ry, gap in eyes:
            ryE = ry * e
            pr = min(0.52 * min(rx, ry) * P["pupil"], ryE * 0.95)
            px = cx + gl[0] * max(rx - pr, 0) * 0.9
            py = cy + gl[1] * max(ryE - pr, 0) * 0.9
            c, p = self._T([(cx, cy), (px, py)])
            eye_px.append((c, rx * S * ax, ryE * S, p, pr * S * ax, pr * S, e > 0.25))

        allp = np.vstack([l[0] for l in lines] + [np.array([ep[0]]) for ep in eye_px])
        margin = 0.45 * S + 8
        x0 = max(0, int(allp[:, 0].min() - margin)); y0 = max(0, int(allp[:, 1].min() - margin))
        x1 = min(win.width, int(allp[:, 0].max() + margin)); y1 = min(win.height, int(allp[:, 1].max() + margin))
        W, H = x1 - x0, y1 - y0
        if W < 4 or H < 4:
            return

        surf = pygame.Surface((W * SS, H * SS), 0, 32)
        surf.fill((0, 0, 0))
        off = np.array([x0, y0], float)

        def pt(p):
            return ((p[0] - off[0]) * SS, (p[1] - off[1]) * SS)

        for pts, w, closed in lines:
            q = [pt(p) for p in pts]
            wi = max(1, int(w * SS))
            if len(q) >= 2:
                pygame.draw.lines(surf, body, closed, q, wi)
            for p in q:
                pygame.draw.circle(surf, body, (int(p[0]), int(p[1])), wi // 2)

        def ell(c, rx, ry, color):
            cx, cy = pt(c)
            rx, ry = max(1, rx * SS), max(1, ry * SS)
            pygame.draw.ellipse(surf, color, pygame.Rect(int(cx - rx), int(cy - ry), int(2 * rx), int(2 * ry)))

        for c, rx, ry, p, prx, pry, show in eye_px:
            ell(c, rx + 0.035 * S, ry + 0.035 * S, body)          # coloured rim
            ell(c, rx, ry, pal["eye"])
            if show:
                ell(p, prx, pry, (14, 10, 22))
                ell((p[0] + prx * 0.35, p[1] - pry * 0.35), prx * 0.3, pry * 0.3, pal["eye"])

        final = pygame.transform.smoothscale(surf, (W, H))
        glow = pygame.transform.smoothscale(
            pygame.transform.smoothscale(final, (max(2, W // 5), max(2, H // 5))), (W, H))
        k = int(255 * (0.55 + 0.45 * P["blush"]))
        glow.fill((k, k, k), special_flags=pygame.BLEND_RGB_MULT)
        final.blit(glow, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        if self._flicker < 1.0:
            f = int(255 * self._flicker)
            final.fill((f, f, f), special_flags=pygame.BLEND_RGB_MULT)
        win.screen.blit(final, (x0, y0), special_flags=pygame.BLEND_RGB_ADD)