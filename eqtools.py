"""
eqtools.py - colored LaTeX-style equations + a Stage that animates them.

Equations are typeset with matplotlib's built-in math renderer (no LaTeX install needed).
Each piece ("token") is its own colour, so every symbol can have its own colour, and tokens
with the same key glide to their new place when you Morph one equation into another.

    from eqtools import *
    d = lambda: T("d", TEA, key="d")
    eq = row(T("V", AMB, "V"), op("="), frac(row(T(r"\\pi", VIO), d()), T("3", GRY)))

    stage = Stage(win, scene)                       # scene = anything with .render() (or None)
    stage.play(1.0, Write("l1", eq, (40, 150)))     # write it on
    stage.play(1.0, Morph("l1", other_eq))          # matching keys glide, the rest cross-fade
    stage.play(0.5, Fade("l1"))

Positions are (x of the left edge, y of the text baseline); use anchor="center" to centre.

NOTE ON MATHPIX: Mathpix is an OCR service (image -> LaTeX). It cannot render equations, so it is
not used for drawing. `mathpix_to_latex()` below is optional: it turns a photo/screenshot of an
equation into LaTeX source you can paste into T(...). It needs your own API keys.
"""
import base64
import math
import os

import numpy as np
import pygame
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["mathtext.fontset"] = "cm"
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser

FS = 30                              # base font size in pixels (change with set_font_size)
BAR = (205, 210, 222)                # fraction-bar colour
GRY, WHT = (205, 210, 222), (245, 247, 250)

_parser = MathTextParser("agg")
_fonts = {}


def set_font_size(px):
    global FS
    FS = px


def smooth(t):
    return t * t * (3 - 2 * t)


def linear(t):
    return t


def _lerp(a, b, t):
    return tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))


def _font(size):
    size = int(round(size))
    if not pygame.font.get_init():
        pygame.font.init()
    if size not in _fonts:
        _fonts[size] = pygame.font.SysFont("dejavusans,arial,helvetica,sans", size)
    return _fonts[size]


# leaves & layouts
class Leaf:
    """One coloured piece: a bit of LaTeX, a plain-text string, or a solid rectangle."""

    def __init__(self, kind, content, color, size, key=None, w=0, h=0):
        self.kind, self.content, self.key = kind, content, key
        self.color, self.size, self._tint = tuple(color), size, {}
        if kind == "tex":
            r = _parser.parse(f"${content}$", dpi=144, prop=FontProperties(size=size))
            img = np.ascontiguousarray(r.image)
            H, W = img.shape
            big = pygame.Surface((W, H), pygame.SRCALPHA)
            px = pygame.surfarray.pixels3d(big); px[:] = 255; del px
            al = pygame.surfarray.pixels_alpha(big); al[:] = img.T; del al
            self.base = pygame.transform.smoothscale(big, (max(1, W // 2), max(1, H // 2)))
            self.asc, self.desc = (H - r.depth) / 2, r.depth / 2
        elif kind == "text":
            f = _font(size)
            self.base = f.render(content, True, (255, 255, 255))
            self.asc = f.get_ascent()
            self.desc = self.base.get_height() - self.asc
        else:  # rect
            self.base = pygame.Surface((max(1, int(w)), max(1, int(h))), pygame.SRCALPHA)
            self.base.fill((255, 255, 255, 255))
            self.asc, self.desc = h, 0
        self.w = self.base.get_width()

    def tinted(self, color):
        c = tuple(int(v) for v in color)
        s = self._tint.get(c)
        if s is None:
            s = self.base.copy()
            s.fill((*c, 255), special_flags=pygame.BLEND_RGBA_MULT)
            if len(self._tint) > 48:
                self._tint.clear()
            self._tint[c] = s
        return s


def _blit(win, leaf, X, Y, color, alpha):
    s = leaf.tinted(color)
    if alpha < 0.995:
        s = s.copy()
        s.set_alpha(int(255 * max(0.0, alpha)))
    win.screen.blit(s, (round(X), round(Y - leaf.asc)))


class Layout:
    """A group of leaves positioned relative to a baseline (what row/frac/T return)."""

    def __init__(self, w, asc, desc, items):
        self.w, self.asc, self.desc, self.items = w, asc, desc, items

    def shifted(self, dx, dy):
        return [(l, x + dx, y + dy) for l, x, y in self.items]

    def placed(self, pos, anchor="left"):
        ox = pos[0] - (self.w / 2 if anchor == "center" else self.w if anchor == "right" else 0)
        return [(l, ox + x, pos[1] + y) for l, x, y in self.items]

    def draw(self, win, pos, anchor="left", alpha=1.0, reveal=1.0, tint=None):
        items = self.placed(pos, anchor)
        n = len(items)
        order = sorted(range(n), key=lambda i: items[i][1] + items[i][0].w / 2)
        rank = {i: r for r, i in enumerate(order)}
        for i, (leaf, X, Y) in enumerate(items):
            a, dy = alpha, 0.0
            if reveal < 1.0:                                   # write-on: left to right, rising in
                loc = min(1.0, max(0.0, (reveal - rank[i] / max(n, 1) * 0.65) / 0.35))
                a, dy = a * loc, (1 - loc) * FS * 0.5
            if a <= 0.003:
                continue
            col = leaf.color
            if tint and leaf.key in tint:
                col = _lerp(col, *tint[leaf.key])
            _blit(win, leaf, X, Y + dy, col, a)


def _wrap(leaf):
    return Layout(leaf.w, leaf.asc, max(leaf.desc, 0), [(leaf, 0, 0)])


# building blocks
def T(latex, color=GRY, key=None, scale=1.0):
    """A piece of LaTeX (math mode) in one colour. `key` lets it glide during a Morph."""
    return _wrap(Leaf("tex", latex, color, FS * scale, key))


def TX(text, color=GRY, size=None, key=None):
    """Plain text (captions, labels)."""
    return _wrap(Leaf("text", text, color, size or FS * 0.8, key))


def sp(px):
    return Layout(px, 0, 0, [])


def row(*parts, gap=None):
    """Place parts left to right on a shared baseline. Numbers in `parts` are extra spaces (px)."""
    g = FS * 0.02 if gap is None else gap
    x, items, asc, desc = 0.0, [], 0.0, 0.0
    for p in parts:
        if isinstance(p, (int, float)):
            x += p
            continue
        items += p.shifted(x, 0)
        x += p.w + g
        asc, desc = max(asc, p.asc), max(desc, p.desc)
    return Layout(max(x - g, 0), asc, desc, items)


def op(symbol, color=GRY, key=None, pad=0.3):
    """A spaced operator such as = + \\cdot"""
    return row(FS * pad, T(symbol, color, key), FS * pad, gap=0)


def frac(num, den, color=BAR):
    pad, axis, th = FS * 0.10, FS * 0.30, max(2.0, FS * 0.06)
    w = max(num.w, den.w) + FS * 0.30
    yn = -(axis + th / 2 + pad + num.desc)
    yd = -axis + th / 2 + pad + den.asc
    bar = Leaf("rect", "", color, FS, w=w, h=th)
    items = num.shifted((w - num.w) / 2, yn) + den.shifted((w - den.w) / 2, yd)
    items.append((bar, 0, -axis + th / 2))
    return Layout(w, -yn + num.asc, yd + den.desc, items)


def lower(layout, px):
    """Shift a layout down by px (use to align tall brackets)."""
    return Layout(layout.w, layout.asc - px, layout.desc + px, layout.shifted(0, px))


# morphing
def draw_morph(win, A, B, e, posA, posB, anchorA="left", anchorB="left", alpha=1.0):
    """Draw A turning into B at progress e (0..1)."""
    ia, ib = A.placed(posA, anchorA), B.placed(posB, anchorB)
    seen, amap = {}, {}
    for leaf, X, Y in ia:
        if leaf.key is not None:
            k = (leaf.key, seen.get(leaf.key, 0)); seen[leaf.key] = k[1] + 1
            amap[k] = (leaf, X, Y)
    seen, used = {}, set()
    for leaf, X, Y in ib:
        k = None
        if leaf.key is not None:
            k = (leaf.key, seen.get(leaf.key, 0)); seen[leaf.key] = k[1] + 1
        if k in amap:
            la, xa, ya = amap[k]
            used.add(k)
            x, y = xa + (X - xa) * e, ya + (Y - ya) * e
            if la.kind == lb_kind(leaf) and la.content == leaf.content:
                _blit(win, leaf, x, y, _lerp(la.color, leaf.color, e), alpha)
            else:                                              # same slot, new content: cross-fade
                _blit(win, la, x, y, la.color, alpha * (1 - e))
                _blit(win, leaf, x, y, leaf.color, alpha * e)
        else:
            _blit(win, leaf, X, Y, leaf.color, alpha * e)
    for k, (la, xa, ya) in amap.items():
        pass
    seen = {}
    for leaf, X, Y in ia:
        k = None
        if leaf.key is not None:
            k = (leaf.key, seen.get(leaf.key, 0)); seen[leaf.key] = k[1] + 1
        if k not in used:
            _blit(win, leaf, X, Y, leaf.color, alpha * (1 - e))


def lb_kind(leaf):
    return leaf.kind


# stage + actions
class Item:
    def __init__(self, eq, pos, anchor):
        self.eq, self.pos, self.anchor = eq, np.array(pos, float), anchor
        self.alpha, self.reveal, self.morph, self.tint = 1.0, 1.0, None, {}


class Stage:
    """Draws the 3D scene (optional) plus equations on top, one frame at a time."""

    def __init__(self, win, scene=None):
        self.win, self.scene, self.items, self.overlays = win, scene, {}, []

    def frame(self):
        if self.scene is not None:
            self.scene.render()
        else:
            self.win.clear()
        for it in list(self.items.values()):
            if it.morph:
                B, e, posB, anchorB = it.morph
                draw_morph(self.win, it.eq, B, e, it.pos, posB, it.anchor, anchorB, it.alpha)
            else:
                it.eq.draw(self.win, it.pos, it.anchor, it.alpha, it.reveal, it.tint)
        for fn in self.overlays:
            fn(self)
        self.win.capture()

    def play(self, seconds=1.0, *actions, ease=smooth):
        """Run actions together for `seconds`, one rendered frame at a time."""
        for a in actions:
            a.begin(self)
        n = max(1, round(seconds * self.win.fps))
        for i in range(1, n + 1):
            e = ease(i / n)
            for a in actions:
                a.step(self, e)
            self.frame()
        for a in actions:
            a.end(self)

    def wait(self, seconds=1.0):
        self.play(seconds)


class Set:
    """Tween any attribute (float, tuple or numpy array) to a new value: Set(scene, "phi", 70)."""

    def __init__(self, obj, attr, value):
        self.obj, self.attr, self.value = obj, attr, np.asarray(value, float)

    def begin(self, st):
        self.start = np.asarray(getattr(self.obj, self.attr), float).copy()

    def step(self, st, e):
        v = self.start + (self.value - self.start) * e
        setattr(self.obj, self.attr, float(v) if v.ndim == 0 else v)

    def end(self, st):
        pass


class Show:
    def __init__(self, name, eq, pos, anchor="left"):
        self.name, self.eq, self.pos, self.anchor = name, eq, pos, anchor

    def begin(self, st):
        st.items[self.name] = Item(self.eq, self.pos, self.anchor)

    def step(self, st, e):
        pass

    def end(self, st):
        pass


class Write(Show):
    """Write an equation on, left to right."""

    def begin(self, st):
        super().begin(st)
        st.items[self.name].reveal = 0.0

    def step(self, st, e):
        st.items[self.name].reveal = e

    def end(self, st):
        st.items[self.name].reveal = 1.0


class Morph:
    """Turn the equation called `name` into `eq_b` (matching keys glide; the rest cross-fade)."""

    def __init__(self, name, eq_b, pos=None, anchor=None):
        self.name, self.eq_b, self.pos, self.anchor = name, eq_b, pos, anchor

    def begin(self, st):
        it = st.items[self.name]
        pos = it.pos if self.pos is None else np.array(self.pos, float)
        it.morph = (self.eq_b, 0.0, pos, self.anchor or it.anchor)

    def step(self, st, e):
        B, _, pos, anc = st.items[self.name].morph
        st.items[self.name].morph = (B, e, pos, anc)

    def end(self, st):
        it = st.items[self.name]
        _, _, pos, anc = it.morph
        it.eq, it.pos, it.anchor, it.morph = self.eq_b, pos, anc, None


class Fade:
    """Fade an equation out (name=None fades everything). remove=False just dims it."""

    def __init__(self, name=None, to=0.0, remove=True):
        self.name, self.to, self.remove = name, to, remove

    def begin(self, st):
        self.names = list(st.items) if self.name is None else [self.name]
        self.start = {n: st.items[n].alpha for n in self.names if n in st.items}

    def step(self, st, e):
        for n, a0 in self.start.items():
            st.items[n].alpha = a0 + (self.to - a0) * e

    def end(self, st):
        if self.remove and self.to <= 0:
            for n in self.start:
                st.items.pop(n, None)


class Move:
    def __init__(self, name, pos):
        self.name, self.pos = name, np.array(pos, float)

    def begin(self, st):
        self.start = st.items[self.name].pos.copy()

    def step(self, st, e):
        st.items[self.name].pos = self.start + (self.pos - self.start) * e

    def end(self, st):
        pass


class Tint:
    """Highlight every leaf with this key in `color` (amount 0..1)."""

    def __init__(self, name, key, color, amount=1.0):
        self.name, self.key, self.color, self.amount = name, key, color, amount

    def begin(self, st):
        self.a0 = st.items[self.name].tint.get(self.key, (self.color, 0.0))[1]

    def step(self, st, e):
        st.items[self.name].tint[self.key] = (self.color, self.a0 + (self.amount - self.a0) * e)

    def end(self, st):
        if self.amount <= 0:
            st.items[self.name].tint.pop(self.key, None)

def mathpix_to_latex(image_path, app_id=None, app_key=None):
    """Image of an equation -> LaTeX string via the Mathpix OCR API (needs your own keys).
    Set MATHPIX_APP_ID / MATHPIX_APP_KEY in your environment. Not used by the animation itself."""
    import requests
    app_id = app_id or os.environ["MATHPIX_APP_ID"]
    app_key = app_key or os.environ["MATHPIX_APP_KEY"]
    with open(image_path, "rb") as f:
        src = "data:image/png;base64," + base64.b64encode(f.read()).decode()
    r = requests.post("https://api.mathpix.com/v3/text",
                      headers={"app_id": app_id, "app_key": app_key},
                      json={"src": src, "formats": ["text"], "math_inline_delimiters": ["$", "$"]},
                      timeout=30)
    r.raise_for_status()
    return r.json().get("text", "")