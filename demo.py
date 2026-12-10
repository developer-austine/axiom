from load_canva.window import Window
from mathbeings import MathBeing

with Window(width=1280, height=720, fps=30, preview=True) as win:

    pi = MathBeing(win, "pi", pos=(400, 400), scale=140)
    pi.say("C / d = pi")

    win.wait()   # keep the window open (X or Esc to close)