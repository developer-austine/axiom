"""Typewriter effect that draws on top of a load_canva.Window."""
import math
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