from load_canva.window import Window
from manim_default_exports import typewrite

# Opens a live window on a black grid canvas. No video is written.
with Window(width=1280, height=720, fps=30, preview=True) as win:
    typewrite(win, "Hello, world.", fontsize=72, cps=10)

    win.wait()