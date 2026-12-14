"""
Expected volume of the overlap of two random unit spheres that intersect.
Run:  python sphere_intersection.py              live window, nothing saved
      python sphere_intersection.py --save       saves renders/sphere_intersection.mp4
      python sphere_intersection.py --save --watch   saves and shows the window (see recorder.py)
Colours are the same everywhere:  d teal | h coral | V amber | pi violet | f green
Both spheres' surfaces inside the other sphere share ONE lens colour (amber = V).
"""
import os
import numpy as np

from load_canva.window import Window
from manim_default_exports import typewrite
import eqtools as et
from eqtools import T, TX, row, frac, op, sp, Stage, Write, Morph, Fade, Set, GRY
from solids import SolidScene, OrbitAround

from recorder import Recorder, options

opts = options()
PREVIEW = opts.preview and os.environ.get("PREVIEW", "1") == "1"
FPS = int(os.environ.get("FPS", "30"))
SPEED = float(os.environ.get("SPEED", "1.3"))     # speed of the MOVING parts (camera, writing); 1.0 = slowest
BEAT = float(os.environ.get("BEAT", "2.0"))       # seconds to pause after each step so you can explain it

#  colours
AMB, COR, TEA = (255, 190, 70), (255, 112, 112), (70, 225, 205)
VIO, GRN = (184, 140, 255), (110, 235, 140)
BLUE, ROSE = (95, 160, 255), (255, 125, 170)        # the two spheres

#  symbol builders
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

#  the equations
E1 = row(T("V_{cap}", AMB, "V"), eq(), frac(row(pi_(), T("h^{2}", COR, "h2")), n("3")), par(n("3"), minus(), h_()))
E2 = row(h_(), eq("eq2"), n("1"), minus(), frac(d_(), n("2")), eq("eq3"), frac(row(n("2"), minus(), d_()), n("2")))
E3 = row(Vd(), eq(), n("2"), dot(), frac(pi_(), n("3")), dot(), frac(m2d(), n("4")), dot(), frac(row(n("4"), plus(), d_()), n("2")))
E4 = row(Vd(), eq(), frac(row(pi_(), p4d(), m2d()), n("12")))
C1 = row(V_(), n("("), T("0", TEA, "d"), n(")"), eq(), frac(row(pi_(), n(r"\cdot 4\cdot 4")), n("12")), eq(),
         frac(row(n("4"), pi_()), n("3")))
C2 = row(V_(), n("("), T("2", TEA, "d"), n(")"), eq(), frac(row(pi_(), n(r"\cdot 6\cdot 0")), n("12")), eq(),
         T("0", AMB))

F0 = row(T(r"V_{ball}", GRY), eq(), frac(n("4"), n("3")), pi_(), n(r"\,2^{3}"), eq(), frac(row(n("32"), pi_()), n("3")))
F1 = row(fd(), eq(), frac(row(n("4"), pi_(), d2(), dd()), frac(row(n("32"), pi_()), n("3"))), eq(),
         frac(row(n("3"), d2()), n("8")))
F2 = row(INT(), frac(row(n("3"), d2()), n("8")), dd(), eq(), frac(n("1"), n("8")), dot(), n("8"), eq(), n("1"))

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


# the film (maths only)
# Moving parts run at SPEED; after every step the picture holds for BEAT seconds (real time, not
# sped up) so you have time to explain it. Want more time per step?  BEAT=3 python ... --save
with Window(width=1280, height=720, fps=FPS, preview=PREVIEW) as win, Recorder(win, opts.save) as rec:
    typewrite(win, "E[ volume of two overlapping unit spheres ]", fontsize=46, cps=40, hold=0.4, fade=0.2)

    scene = SolidScene(win, center=(990, 375), phi=66, theta=-55, distance=22, unit_px=120)
    A = scene.add_sphere("A", (0, 0, 0), 1, BLUE)
    B = scene.add_sphere("B", (4.2, 0, 0), 1, ROSE)
    scene.lens_on = True                       # overlap gets its own colour, shared by both spheres
    st = Stage(win, scene, speed=SPEED)

    def beat(k=1.0):
        st.wait(BEAT * k, speed=1.0)           # a pause for you to talk over

    #  B flies in, then we look at the overlap from every angle
    st.play(3.2, Set(B, "center", (1.3, 0, 0)), Set(scene, "theta", -40))
    ax_fn, ring_fn, read_fn = scene.show_axis(), scene.show_ring(), scene.show_readout((690, 672))
    st.play(0.5, Write("legend", LEGEND, (40, 696)))
    beat()
    st.play(7, Set(scene, "theta", scene.theta + 360), OrbitAround(B, A, axis=(0.4, 0.3, 1), degrees=360), ease=et.linear)
    st.play(2.5, Set(scene, "phi", 108))                 # look from underneath
    st.play(2.5, Set(scene, "phi", 62), Set(scene, "theta", scene.theta + 60))
    B.center = np.array([1.3, 0.0, 0.0])
    beat()

    #  Step 1: volume of the lens for centre distance d
    cap_fn = scene.show_cap_height()
    st.play(1.7, Write("l1", E1, (40, 150))); beat()
    st.play(1.7, Write("l2", E2, (40, 250))); beat()
    st.play(1.7, Morph("l1", E3)); beat()                # two caps: V(d) = 2 V_cap, with h substituted
    st.play(1.7, Morph("l1", E4), Fade("l2")); beat()
    st.play(1.5, Write("l3", C1, (40, 330)), Set(B, "center", (0.02, 0, 0))); beat(0.7)    # d = 0: full sphere
    st.play(1.5, Write("l4", C2, (40, 420)), Set(B, "center", (2.0, 0, 0))); beat(0.7)     # d = 2: just touching
    st.play(1.3, Set(B, "center", (1.3, 0, 0)))

    #  Step 2: where can B's centre be? (ball of radius 2, shells of radius d)
    st.play(0.6, Fade("l1"), Fade("l3"), Fade("l4"))
    scene.hide(cap_fn); scene.hide(ring_fn)
    ball_fn, shell_fn = scene.show_ball(2.0), scene.show_shell()
    st.play(1.6, Write("l1", F0, (40, 150)), Set(scene, "phi", 70)); beat()
    st.play(5, OrbitAround(B, A, axis=(0.2, 0.3, 1), degrees=360), Set(scene, "theta", scene.theta + 120), ease=et.linear)
    st.play(1.8, Write("l2", F1, (40, 280)), Set(B, "center", (0.7, 0.5, 0.4))); beat()
    st.play(1.8, Write("l3", F2, (40, 410)), Set(B, "center", (1.5, -0.8, -0.6))); beat()

    #  Steps 3-5: set up, expand, integrate (the camera keeps drifting round)
    st.play(0.6, Fade("l1"), Fade("l2"), Fade("l3"))
    st.overlays.append(lambda stage: setattr(scene, "theta", scene.theta + 0.2))
    scene.hide(ball_fn); scene.hide(shell_fn)
    st.play(1.6, Write("l1", G1, (40, 150)), Set(B, "center", (1.3, 0, 0))); beat()
    st.play(1.7, Morph("l1", G2)); beat()
    st.play(1.8, Morph("l1", G3)); beat()
    st.play(1.4, Write("h1", H1, (40, 270))); beat(0.75)
    st.play(1.4, Write("h2", H2, (40, 360))); beat(0.75)
    st.play(1.4, Write("h3", H3, (40, 450))); beat()
    st.play(0.6, Fade("h1"), Fade("h2"), Fade("h3"))
    st.play(1.6, Write("i1", I1, (40, 290))); beat()
    st.play(1.8, Write("i2", I2, (40, 390))); beat()
    st.play(1.6, Write("i3", I3, (40, 490))); beat()
    st.play(2.0, Write("j", J, (40, 610)))               # the answer: pi/6
    beat(1.5)
    rec.stop()                                           # write the video file now
    win.wait()                                           # live window stays open (preview only)