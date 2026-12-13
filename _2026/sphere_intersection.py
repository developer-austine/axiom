"""
Expected volume of the overlap of two random unit spheres that intersect.
Run:  python sphere_solution.py      (opens the live window; no video is written)
Colours are the same everywhere:  d teal | h coral | V amber | pi violet | f green
Both spheres' surfaces inside the other sphere share ONE lens colour (amber = V).
"""
import os
import numpy as np

from load_canva.window import Window
from manim_default_exports import typewrite
import eqtools as et
from eqtools import (T, TX, row, frac, op, sp, Stage, Write, Morph, Fade, Move, Set, Tint, GRY, WHT)
from solids import SolidScene, OrbitAround, MonteCarlo

PREVIEW = os.environ.get("PREVIEW", "1") == "1"
FPS = int(os.environ.get("FPS", "30"))

# colours
AMB, COR, TEA = (255, 190, 70), (255, 112, 112), (70, 225, 205)
VIO, GRN = (184, 140, 255), (110, 235, 140)
BLUE, ROSE = (95, 160, 255), (255, 125, 170)        # the two spheres

# symbol builders
et.set_font_size(30)
n = lambda s: T(s, GRY)
d_ = lambda k="d": T("d", TEA, k)
d2 = lambda: T("d^{2}", TEA, "d2")
h_ = lambda: T("h", COR, "h")
pi_ = lambda: T(r"\pi", VIO, "pi")
V_ = lambda: T("V", AMB, "V")
f_ = lambda: T("f", GRN, "f")
plus, minus, dot = (lambda: op("+")), (lambda: op("-")), (lambda: op(r"\cdot"))
eq = lambda k="eq": op("=", key=k)
par = lambda *p: row(n("("), *p, n(")"))
sq = lambda *p: row(n("("), *p, n(")^{2}"))
dd = lambda: row(n(r"\,\mathrm{d}"), d_("dd"))
INT = lambda: T(r"\int_{0}^{2}", GRY, scale=1.25)
Vd = lambda: row(V_(), par(d_()))
fd = lambda: row(f_(), par(d_()))
EV = lambda: row(n("E["), V_(), n("]"))
p4d = lambda: par(n("4"), plus(), d_())
m2d = lambda: sq(n("2"), minus(), d_())
dp = lambda k: T("d^{%d}" % k, TEA, "d%d" % k)

# the equations
E1 = row(T("V_{cap}", AMB, "V"), eq(), frac(row(pi_(), T("h^{2}", COR, "h2")), n("3")), par(n("3"), minus(), h_()))
E2 = row(h_(), eq("eq2"), n("1"), minus(), frac(d_(), n("2")), eq("eq3"), frac(row(n("2"), minus(), d_()), n("2")))
E3 = row(Vd(), eq(), n("2"), dot(), frac(pi_(), n("3")), dot(), frac(m2d(), n("4")), dot(), frac(row(n("4"), plus(), d_()), n("2")))
E4 = row(Vd(), eq(), frac(row(pi_(), p4d(), m2d()), n("12")))
C1 = row(V_(), n("("), T("0", TEA, "d"), n(")"), eq(), frac(row(pi_(), n(r"\cdot 4\cdot 4")), n("12")), eq(),
         frac(row(n("4"), pi_()), n("3")), sp(18), TX("the full sphere", GRN, 22))
C2 = row(V_(), n("("), T("2", TEA, "d"), n(")"), eq(), frac(row(pi_(), n(r"\cdot 6\cdot 0")), n("12")), eq(),
         T("0", AMB), sp(18), TX("they just touch", GRN, 22))

F0 = row(TX("ball", GRY, 24), eq(), frac(n("4"), n("3")), pi_(), n(r"\,2^{3}"), eq(), frac(row(n("32"), pi_()), n("3")))
F1 = row(fd(), eq(), frac(row(n("4"), pi_(), d2(), dd()), frac(row(n("32"), pi_()), n("3"))), eq(),
         frac(row(n("3"), d2()), n("8")))
F2 = row(INT(), frac(row(n("3"), d2()), n("8")), dd(), eq(), frac(n("1"), n("8")), dot(), n("8"), eq(), n("1"),
         sp(10), T(r"\checkmark", GRN))

G1 = row(EV(), eq("eqG"), INT(), Vd(), fd(), dd())
G2 = row(EV(), eq("eqG"), INT(), frac(row(pi_(), p4d(), m2d()), n("12")), dot(), frac(row(n("3"), d2()), n("8")), dd())
G3 = row(EV(), eq("eqG"), frac(pi_(), n("32")), INT(), d2(), p4d(), m2d(), dd())

H1 = row(m2d(), eq(), n("4"), minus(), n("4"), d_(), plus(), d2())
H2 = row(p4d(), par(n("4"), minus(), n("4"), d_(), plus(), d2()), eq(), dp(3), minus(), n("12"), d_(), plus(), n("16"))
H3 = row(d2(), p4d(), m2d(), eq(), dp(5), minus(), n("12"), dp(3), plus(), n("16"), d2())

I1 = row(INT(), par(dp(5), minus(), n("12"), dp(3), plus(), n("16"), d2()), dd())
I2 = row(eq(), T("[", GRY, scale=2.0), frac(dp(6), n("6")), minus(), n("3"), dp(4), plus(),
         frac(row(n("16"), dp(3)), n("3")), T("]", GRY, scale=2.0), T(r"{}_{0}^{2}", GRY))
I3 = row(eq(), frac(n("32"), n("3")), minus(), n("48"), plus(), frac(n("128"), n("3")), eq(), frac(n("16"), n("3")))

J = row(EV(), eq("eqG"), frac(pi_(), n("32")), dot(), frac(n("16"), n("3")), eq(), frac(pi_(), n("6")),
        op(r"\approx"), n("0.524"))

LEGEND = row(TX("d  centre distance", TEA, 20), sp(26), TX("h  cap height", COR, 20), sp(26),
             TX("V  volume", AMB, 20), sp(26), TX("f  density of d", GRN, 20))


def caption(text, size=26):
    return TX(text, WHT, size)


# the film
with Window(width=1280, height=720, fps=FPS, preview=PREVIEW) as win:
    typewrite(win, "E[ volume of two overlapping unit spheres ]", fontsize=46, cps=22, hold=0.9, fade=0.4)

    scene = SolidScene(win, center=(990, 375), phi=66, theta=-55, distance=22, unit_px=120)
    A = scene.add_sphere("A", (0, 0, 0), 1, BLUE)
    B = scene.add_sphere("B", (4.2, 0, 0), 1, ROSE)
    scene.lens_on = True                       # overlap gets its own colour, shared by both spheres
    st = Stage(win, scene)

    def clear(*names):
        st.play(0.6, *[Fade(nm) for nm in names])

    # the question, B flies in, then we look at it from every angle
    st.play(0.8, Write("cap", caption("Two unit spheres, placed at random, that overlap."), (40, 52)))
    st.play(0.8, Write("cap2", TX("What is the expected volume of the overlap?", GRY, 22), (40, 88)))
    st.play(3.5, Set(B, "center", (1.3, 0, 0)), Set(scene, "theta", -40))
    ax_fn, ring_fn, read_fn = scene.show_axis(), scene.show_ring(), scene.show_readout((690, 672))
    st.wait(0.6)
    st.play(7, Set(scene, "theta", scene.theta + 360), OrbitAround(B, A, axis=(0.4, 0.3, 1), degrees=360), ease=et.linear)
    st.play(3, Set(scene, "phi", 108))              # look from underneath
    st.play(3, Set(scene, "phi", 62), Set(scene, "theta", scene.theta + 60))
    B.center = np.array([1.3, 0.0, 0.0])
    st.play(0.6, Write("legend", LEGEND, (40, 696)))

    # Step 1: volume of the lens for a given d
    clear("cap", "cap2")
    st.play(0.8, Write("cap", caption("Step 1 · volume of the lens for centre distance d"), (40, 52)))
    cap_fn = scene.show_cap_height()
    st.play(1.6, Write("l1", E1, (40, 170)))
    st.play(1.6, Write("l2", E2, (40, 270)))
    st.wait(1.0)
    st.play(1.6, Morph("l1", E3))                   # two caps: V(d) = 2 * V_cap with h substituted
    st.wait(0.8)
    st.play(1.6, Morph("l1", E4), Fade("l2"))
    st.wait(0.6)
    st.play(1.4, Write("l3", C1, (40, 330)), Set(B, "center", (0.02, 0, 0)))     # d = 0: full sphere
    st.wait(0.5)
    st.play(1.4, Write("l4", C2, (40, 420)), Set(B, "center", (2.0, 0, 0)))      # d = 2: just touching
    st.wait(0.5)
    st.play(1.6, Set(B, "center", (1.3, 0, 0)))

    # Step 2: where can B be?
    clear("l1", "l3", "l4", "cap")
    scene.hide(cap_fn); scene.hide(ring_fn)
    st.play(0.8, Write("cap", caption("Step 2 · B's centre is uniform in a ball of radius 2 around A"), (40, 52)))
    ball_fn, shell_fn = scene.show_ball(2.0), scene.show_shell()
    st.play(1.4, Write("l1", F0, (40, 170)), Set(scene, "phi", 70))
    st.play(5, OrbitAround(B, A, axis=(0.2, 0.3, 1), degrees=360), Set(scene, "theta", scene.theta + 120), ease=et.linear)
    st.play(1.8, Write("l2", F1, (40, 300)), Set(B, "center", (0.7, 0.5, 0.4)))
    st.play(1.8, Write("l3", F2, (40, 430)), Set(B, "center", (1.5, -0.8, -0.6)))
    st.wait(1.0)

    # Steps 3-5: set up, expand, integrate (camera keeps drifting round)
    clear("l1", "l2", "l3", "cap")
    drift = lambda stage: setattr(scene, "theta", scene.theta + 0.2)
    st.overlays.append(drift)
    scene.hide(ball_fn); scene.hide(shell_fn)
    st.play(0.8, Write("cap", caption("Step 3 · set up the expectation"), (40, 52)), Set(B, "center", (1.3, 0, 0)))
    st.play(1.6, Write("l1", G1, (40, 170)))
    st.wait(0.6)
    st.play(1.6, Morph("l1", G2))
    st.wait(0.6)
    st.play(1.8, Morph("l1", G3))
    st.wait(0.6)
    st.play(0.6, Fade("cap"))
    st.play(0.8, Write("cap", caption("Step 4 · expand the polynomial"), (40, 52)))
    st.play(1.5, Write("h1", H1, (40, 290)))
    st.play(1.5, Write("h2", H2, (40, 380)))
    st.play(1.5, Write("h3", H3, (40, 470)))
    st.wait(1.0)
    clear("h1", "h2", "h3", "cap")
    st.play(0.8, Write("cap", caption("Step 5 · integrate"), (40, 52)))
    st.play(1.6, Write("i1", I1, (40, 300)))
    st.play(1.8, Write("i2", I2, (40, 400)))
    st.play(1.6, Write("i3", I3, (40, 500)))
    st.wait(1.0)

    # Step 6: finish, then check by random sampling
    clear("cap")
    st.play(0.8, Write("cap", caption("Step 6 · finish"), (40, 52)))
    st.play(1.8, Write("j", J, (40, 610)))
    st.play(0.8, Tint("j", "pi", AMB, 1.0))
    st.wait(0.8)
    clear("l1", "i1", "i2", "i3")
    st.overlays.remove(drift)
    scene.hide(ax_fn); scene.hide(read_fn)
    st.play(0.8, Fade("cap"), Move("j", (40, 200)), Set(scene, "phi", 70))
    st.play(0.8, Write("cap", caption("Check: sample random sphere pairs and average the overlap volume"), (40, 52)))
    ball_fn = scene.show_ball(2.0)
    mc = MonteCarlo(scene, total=20000)
    st.play(5, Set(mc, "n", 40), ease=et.linear)
    st.play(8, Set(mc, "n", 20000), Set(scene, "theta", scene.theta + 100))
    st.wait(2.5)
    win.wait()