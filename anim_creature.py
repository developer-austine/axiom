"""
creature.py - original animated vector characters for the engine.
"""

import math
import random

import numpy as np
import pygame
from pygame import gfxdraw

PALETTES = {
    "jua":    dict(body=(244, 176, 59),  shade=(201, 124, 32), belly=(255, 228, 165),
                   leaf=(96, 200, 110),  vein=(46, 136, 76)),
    "bahari": dict(body=(70, 198, 192),  shade=(34, 140, 150), belly=(196, 247, 238),
                   leaf=(150, 220, 90),  vein=(70, 150, 50)),
    "waridi": dict(body=(238, 108, 152), shade=(184, 62, 108), belly=(255, 208, 222),
                   leaf=(96, 200, 110),  vein=(46, 136, 76)),
}
COMMON = dict(eye=(250, 250, 245), pupil=(34, 24, 40), mouth=(74, 24, 36), blush=(255, 118, 112))

# smile: -1 frown .. 1 grin | open: mouth open 0..1 | brow_l/r: +angry (inner end down), -worried
# brow_raise: brows up | eye_open: 1 normal | pupil: size | perk: leaves (-1 droop .. 1.3 straight up)
EXPRESSIONS = {
    "neutral":   dict(smile=.2,  open=0,  mouth_w=.26, mouth_x=0,   brow_l=0,   brow_r=0,   brow_raise=0,   eye_open=1,   pupil=1,    perk=.6,   blush=.15, tilt=0),
    "happy":     dict(smile=1,   open=.55, mouth_w=.34, mouth_x=0,  brow_l=0,   brow_r=0,   brow_raise=.35, eye_open=.9,  pupil=1.05, perk=1.1,  blush=.9,  tilt=0),
    "excited":   dict(smile=1,   open=.9, mouth_w=.36, mouth_x=0,   brow_l=0,   brow_r=0,   brow_raise=.7,  eye_open=1.1, pupil=1.1,  perk=1.3,  blush=1,   tilt=0),
    "sad":       dict(smile=-.9, open=0,  mouth_w=.22, mouth_x=0,   brow_l=-.9, brow_r=-.9, brow_raise=.05, eye_open=.8,  pupil=1.15, perk=-.8,  blush=0,   tilt=-3),
    "surprised": dict(smile=0,   open=1,  mouth_w=.13, mouth_x=0,   brow_l=0,   brow_r=0,   brow_raise=1,   eye_open=1.2, pupil=.7,   perk=1.25, blush=0,   tilt=0),
    "thinking":  dict(smile=-.15, open=0, mouth_w=.17, mouth_x=.14, brow_l=.2,  brow_r=-.2, brow_raise=.45, eye_open=.9,  pupil=1,    perk=.3,   blush=.1,  tilt=-6),
    "confused":  dict(smile=-.25, open=0, mouth_w=.2,  mouth_x=-.1, brow_l=-.9, brow_r=.7,  brow_raise=.3,  eye_open=1,   pupil=1,    perk=.15,  blush=.05, tilt=7),
    "angry":     dict(smile=-.6, open=0,  mouth_w=.24, mouth_x=0,   brow_l=.95, brow_r=.95, brow_raise=-.05, eye_open=.75, pupil=.85, perk=-.2,  blush=0,   tilt=0),
}


def _smooth(t):
    return t * t * (3 - 2 * t)


def _mix(c1, c2, t):
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(c1, c2))


class Creature:
    def __init__(self, window, pos=None, scale=120, palette="jua", expression="neutral",
                 background=None, idle=True, seed=None):
        """
        window     : a load_canva.window.Window
        pos        : pixel position of the body centre (default: window centre)
        scale      : body radius in pixels
        background : callable that draws what is behind the creature each frame
                     (e.g. scene.render). Default: the empty grid canvas.
        """
        self.win = window
        self.pos = np.array(pos if pos is not None else (window.width / 2, window.height / 2), float)
        self.scale = scale
        pal = PALETTES[palette] if isinstance(palette, str) else palette
        self.pal = {**COMMON, **pal}
        self.params = dict(EXPRESSIONS[expression])
        self.background = background
        self.idle = idle
        self.rng = random.Random(seed)

        self.t = 0.0
        self.fx = 1.0                      # facing: 1 or -1 (continuous while turning)
        self._off = np.zeros(2)            # temporary offset (used by hop)
        self._sq = 0.0                     # breathing squash
        self.gaze = np.zeros(2)
        self.gaze_target = np.zeros(2)
        self._blink = 0.0
        self._blink_start = None
        self._next_blink = self.rng.uniform(1.5, 4.0)
        self.talking = False
        self.bubble = None
        self.companions = []
        self.font = pygame.font.SysFont("arial,dejavusans,helvetica,sans", max(18, int(scale * 0.2)))

    # ------------------------------------------------------------ transform
    def _T(self, pts):
        """Creature-local coordinates (body radius = 1, y down) -> screen pixels."""
        p = np.array(pts, float).reshape(-1, 2)
        pv = 0.95                                          # pivot at the feet
        p[:, 0] *= 1 - self._sq * 0.5
        p[:, 1] = pv + (p[:, 1] - pv) * (1 + self._sq)
        ang = math.radians(self.params["tilt"])
        c, s = math.cos(ang), math.sin(ang)
        x, y = p[:, 0], p[:, 1] - pv
        xr = (x * c - y * s) * self.fx
        yr = x * s + y * c + pv
        return np.stack([xr, yr], 1) * self.scale + self.pos + self._off

    # ------------------------------------------------------------ primitives
    def _poly(self, pts, color):
        ip = [(int(round(x)), int(round(y))) for x, y in self._T(pts)]
        if len(ip) >= 3:
            gfxdraw.filled_polygon(self.win.screen, ip, color)
            gfxdraw.aapolygon(self.win.screen, ip, color)

    def _ellipse(self, cx, cy, rx, ry, color, n=36):
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        self._poly(np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a)], 1), color)

    def _stroke(self, pts, width, color, caps=True):
        pts = np.asarray(pts, float)
        tan = np.gradient(pts, axis=0)
        tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
        nrm = np.stack([-tan[:, 1], tan[:, 0]], 1) * width / 2
        self._poly(np.vstack([pts + nrm, (pts - nrm)[::-1]]), color)
        if caps:
            for end in (pts[0], pts[-1]):
                self._ellipse(end[0], end[1], width / 2, width / 2, color, 14)

    def _leaf(self, base, ang_deg, length, perk, color, vein):
        a = math.radians(ang_deg)
        d = np.array([math.sin(a), -math.cos(a)])
        n = np.array([math.cos(a), math.sin(a)])
        s = np.linspace(0, 1, 14)[:, None]
        droop = min(max(0.25 - 0.2 * perk, 0.02), 0.5)
        centre = np.asarray(base) + d * length * s + np.hstack([np.zeros_like(s), droop * s ** 2])
        w = 0.2 * np.sin(np.pi * s) ** 0.8
        self._poly(np.vstack([centre + n * w, (centre - n * w)[::-1]]), color)
        self._stroke(centre[:11], 0.03, vein, caps=False)

    # ------------------------------------------------------------ drawing
    def draw(self):
        """Draw the creature in its current state (no clearing, no capture)."""
        P, pal, t = self.params, self.pal, self.t
        gl = self.gaze.copy()
        gl[0] *= 1 if self.fx >= 0 else -1

        # feet
        for sx in (-1, 1):
            self._ellipse(sx * 0.38, 0.93, 0.22, 0.12, pal["shade"])

        # sprout: stem + two leaves (drawn behind the body so the base is hidden)
        sway = 4 * math.sin(2 * math.pi * t / 2.2) if self.idle else 0
        sway2 = 4 * math.sin(2 * math.pi * t / 2.2 + 1.3) if self.idle else 0
        spread = 65 - 35 * P["perk"]
        self._stroke([(0, -0.8), (0.0, -1.2)], 0.07, pal["vein"])
        self._leaf((0, -1.18), spread + sway, 0.62, P["perk"], pal["leaf"], pal["vein"])
        self._leaf((0, -1.18), -spread + sway2, 0.62, P["perk"], pal["leaf"], pal["vein"])

        # body + belly
        a = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        w = 1 + 0.16 * np.sin(a)
        self._poly(np.stack([0.86 * w * np.cos(a), np.sin(a)], 1), pal["body"])
        self._ellipse(0, 0.7, 0.52, 0.28, pal["belly"])

        # cheeks
        cheek = _mix(pal["body"], pal["blush"], 0.85 * P["blush"])
        for sx in (-1, 1):
            self._ellipse(sx * 0.6, 0.16, 0.13, 0.08, cheek)

        # eyes
        e = max(0.06, P["eye_open"] * (1 - 0.94 * self._blink))
        rx, ry = 0.22, 0.27 * e
        for sx in (-1, 1):
            cx, cy = sx * 0.33, -0.15
            self._ellipse(cx, cy, rx, ry, pal["eye"])
            if e > 0.25:
                pr = min(0.115 * P["pupil"], ry * 0.95)
                px = cx + gl[0] * max(rx - pr, 0) * 0.9
                py = cy + gl[1] * max(ry - pr, 0) * 0.9
                self._ellipse(px, py, pr, pr, pal["pupil"], 24)
                self._ellipse(px + pr * 0.38, py - pr * 0.38, pr * 0.32, pr * 0.32, pal["eye"], 14)

        # eyebrows (inner end = end nearest the middle of the face)
        for sx, tilt in ((-1, P["brow_l"]), (1, P["brow_r"])):
            cx = sx * 0.33
            cy = -0.15 - 0.27 * e - 0.11 - 0.12 * P["brow_raise"]
            ang, hl = tilt * 0.45, 0.15
            u = np.linspace(-1, 1, 7)                    # -1 = outer end, +1 = inner end
            inward = -sx
            bx = cx + inward * u * hl * math.cos(ang)
            by = cy + u * hl * math.sin(ang) - 0.03 * np.sin(np.pi * (u + 1) / 2)
            self._stroke(np.stack([bx, by], 1), 0.055, pal["pupil"])

        # mouth
        s, o = P["smile"], P["open"]
        mw, mx, my = P["mouth_w"], P["mouth_x"], 0.30
        if self.talking:
            o = max(o, 0.5 * abs(math.sin(t * 9)))
            mw = max(mw, 0.2)
        u = np.linspace(-1, 1, 21)
        top_y = my + s * 0.12 * (1 - 2 * u ** 2)
        top = np.stack([mx + u * mw, top_y], 1)
        if o > 0.04:
            bot_y = top_y + o * 0.34 * np.sqrt(np.maximum(0, 1 - u ** 2))
            bot = np.stack([mx + u * mw, bot_y], 1)
            self._poly(np.vstack([top, bot[::-1]]), pal["mouth"])
        self._stroke(top, 0.045, pal["mouth"])

    # ------------------------------------------------------------ bubbles
    def _draw_bubble(self):
        b = self.bubble
        if not b:
            return
        S, win, font = self.scale, self.win, self.font
        lines = b["text"].split("\n")
        shown = b["text"][: int(b["cps"] * (self.t - b["t0"]))].split("\n")
        lh = font.get_linesize()
        pad = int(S * 0.18)
        bw = max(font.size(l)[0] for l in lines) + 2 * pad
        bh = lh * len(lines) + 2 * pad
        head = self._T([[0.0, -1.0]])[0]
        bx = int(min(max(10, head[0] + 0.45 * S), win.width - bw - 10))
        by = int(max(10, head[1] - bh - 0.75 * S))
        col, edge = (250, 250, 245), (40, 40, 55)
        rect = pygame.Rect(bx, by, bw, bh)
        rad = int(pad * 1.1)
        if b["kind"] == "thought":
            tip = (head[0] + 0.62 * S, head[1] + 0.05 * S)
            for i, r in enumerate((0.07, 0.1, 0.14)):
                cx = tip[0] + (bx + pad - tip[0]) * i / 3
                cy = tip[1] + (by + bh - tip[1]) * i / 3
                gfxdraw.filled_circle(win.screen, int(cx), int(cy), int(S * r), col)
                gfxdraw.aacircle(win.screen, int(cx), int(cy), int(S * r), edge)
        else:
            tip = (head[0] + 0.62 * S, head[1] + 0.05 * S)
            base = [(bx + pad, by + bh), (bx + pad * 2.6, by + bh)]
            pygame.draw.aaline(win.screen, edge, base[0], tip)
            pygame.draw.aaline(win.screen, edge, base[1], tip)
            gfxdraw.filled_polygon(win.screen, [(int(x), int(y)) for x, y in base + [tip]], col)
        pygame.draw.rect(win.screen, col, rect, border_radius=rad)
        pygame.draw.rect(win.screen, edge, rect, width=3, border_radius=rad)
        if b["kind"] == "speech":                                   # hide the seam under the tail
            pygame.draw.line(win.screen, col, (bx + pad + 2, by + bh - 1), (bx + pad * 2.6 - 2, by + bh - 1), 4)
        for i, line in enumerate(shown):
            if line:
                win.screen.blit(font.render(line, True, edge), (bx + pad, by + pad + i * lh))

    # ------------------------------------------------------------ per-frame life
    def _tick(self):
        dt = 1.0 / self.win.fps
        self.t += dt
        self.gaze += (self.gaze_target - self.gaze) * min(1.0, dt * 12)
        self._sq = 0.025 * math.sin(2 * math.pi * self.t / 2.8) if self.idle else 0.0
        if self._blink_start is None and self.t >= self._next_blink:
            self._blink_start = self.t
        if self._blink_start is not None:
            p = (self.t - self._blink_start) / 0.16
            if p >= 1:
                self._blink_start = None
                self._next_blink = self.t + self.rng.uniform(2.0, 5.0)
                self._blink = 0.0
            else:
                self._blink = math.sin(math.pi * p)

    def frame(self):
        """Advance time, draw everything (background, companions, self, bubble) and capture."""
        self._tick()
        for c in self.companions:
            c._tick()
        (self.background or self.win.clear)()
        for c in self.companions:
            c.draw()
            c._draw_bubble()
        self.draw()
        self._draw_bubble()
        self.win.capture()

    def _run(self, seconds, step=None):
        n = max(1, round(seconds * self.win.fps))
        for i in range(1, n + 1):
            if step:
                step(i / n)
            self.frame()

    # ------------------------------------------------------------ public animation API
    def link(self, *others):
        """Draw these creatures together on one canvas (they animate while you animate this one)."""
        for o in others:
            if o not in self.companions:
                self.companions.append(o)
            if self not in o.companions:
                o.companions.append(self)
        return self

    def wait(self, seconds=1.0):
        """Idle: breathing, blinking, leaf sway."""
        self._run(seconds)

    def set_expression(self, name):
        self.params = dict(EXPRESSIONS[name])

    def emote(self, name, seconds=0.5):
        """Smoothly change expression."""
        start, target = dict(self.params), EXPRESSIONS[name]

        def step(t):
            k = _smooth(t)
            for key in target:
                self.params[key] = start[key] + (target[key] - start[key]) * k
        self._run(seconds, step)

    def look_at(self, target=None, seconds=0.4):
        """Look at a pixel position (x, y), or straight ahead with None."""
        if target is None:
            self.gaze_target = np.zeros(2)
        else:
            eye = self._T([[0.0, -0.15]])[0]
            v = np.asarray(target, float) - eye
            dist = np.linalg.norm(v)
            self.gaze_target = v / dist * min(1.0, dist / (1.5 * self.scale)) if dist > 1 else np.zeros(2)
        self._run(seconds)

    def blink(self):
        self._blink_start = self.t

    def move_to(self, pos, seconds=1.0):
        start, end = self.pos.copy(), np.asarray(pos, float)
        self._run(seconds, lambda t: setattr(self, "pos", start + (end - start) * _smooth(t)))

    def turn(self, seconds=0.35):
        """Turn around (flip to face the other way)."""
        start = self.fx
        self._run(seconds, lambda t: setattr(self, "fx", start + (-start - start) * _smooth(t)))

    def hop(self, height=0.5, seconds=0.5):
        """A little jump."""
        def step(t):
            self._off = np.array([0.0, -height * self.scale * 4 * t * (1 - t)])
        self._run(seconds, step)
        self._off = np.zeros(2)

    def say(self, text, hold=1.5, cps=16, kind="speech", keep=False):
        """Show a bubble that types out `text` while the creature talks. kind: 'speech' | 'thought'."""
        self.bubble = dict(text=text, kind=kind, cps=cps, t0=self.t)
        self.talking = kind == "speech"
        self._run(len(text) / cps)
        self.talking = False
        self._run(hold)
        if not keep:
            self.bubble = None

    def think(self, text, hold=1.5, cps=16, keep=False):
        self.say(text, hold, cps, kind="thought", keep=keep)

    def clear_bubble(self):
        self.bubble = None