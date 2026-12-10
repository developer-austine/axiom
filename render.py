from load_canva.window import Window
from manim_default_exports import typewrite, Scene3D, print_colored

# Opens a live window on a black grid canvas.
with Window(width=1280, height=720, fps=30, preview=True) as win:
    typewrite(win, "y = x^2 / 2", fontsize=72, cps=10, hold=0.5, fade=0.3)

    scene = Scene3D(win)                       # starts as a flat 2D view (x right, y up)
    scene.add_axes(length=4)
    scene.add_curve(lambda t: (t, t**2 / 2, 0 * t), (-3, 3))      # the parabola
    scene.hold(1)

    scene.move_camera(phi=65, theta=-50, seconds=2.5)             # tilt into 3D
    scene.add_surface(lambda x, y: (x**2 + y**2) / 4, (-2.5, 2.5), (-2.5, 2.5))
    scene.orbit(360, seconds=8)                                   # look from every angle

    win.wait()                                 # keep the window open (X or Esc to close)