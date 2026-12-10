"""A black, grid-lined canvas that renders to video frames (Manim-style, offline)."""
import os
import cv2
import numpy as np
import pygame


class Window:
    def __init__(self, width=1920, height=1080, fps=30,
                 background=(0, 0, 0),
                 show_grid=True, show_axes=False,
                 minor_grid=40, major_grid=200,
                 minor_color=(18, 18, 18), major_color=(38, 38, 38),
                 axis_color=(90, 90, 90),
                 preview=False):
        # Without a live preview we never open a real window (works on servers too)
        if not preview:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()

        self.width, self.height, self.fps = width, height, fps
        self.background = background
        self.show_grid, self.show_axes = show_grid, show_axes
        self.minor_grid, self.major_grid = minor_grid, major_grid
        self.minor_color, self.major_color = minor_color, major_color
        self.axis_color = axis_color
        self.preview = preview

        self.screen = pygame.Surface((width, height))
        self._base = pygame.Surface((width, height))
        self._render_base()

        self.display = pygame.display.set_mode((width, height)) if preview else None
        self._writer = None
        self._clock = pygame.time.Clock()

    #  canvas 
    def _render_base(self):
        """Pre-draw the black background + grid once; clear() just copies it."""
        b, cx, cy = self._base, self.width // 2, self.height // 2
        b.fill(self.background)
        if self.show_grid:
            for unit, color in ((self.minor_grid, self.minor_color),
                                (self.major_grid, self.major_color)):
                for x in range(cx % unit, self.width, unit):
                    pygame.draw.line(b, color, (x, 0), (x, self.height))
                for y in range(cy % unit, self.height, unit):
                    pygame.draw.line(b, color, (0, y), (self.width, y))
        if self.show_axes:
            pygame.draw.line(b, self.axis_color, (cx, 0), (cx, self.height), 2)
            pygame.draw.line(b, self.axis_color, (0, cy), (self.width, cy), 2)

    def clear(self):
        """Reset the screen to the empty black grid canvas."""
        self.screen.blit(self._base, (0, 0))

    #  frames / video 
    def frame(self):
        """Current screen as a BGR numpy array (what cv2 expects)."""
        rgb = pygame.surfarray.array3d(self.screen).transpose(1, 0, 2)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def open_video(self, path="out.mp4"):
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(path, fourcc, self.fps, (self.width, self.height))
        return self

    def capture(self):
        """Record the current screen as one video frame (and show it if previewing)."""
        if self._writer is not None:
            self._writer.write(self.frame())
        if self.display is not None:
            self.display.blit(self.screen, (0, 0))
            pygame.display.flip()
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.close()
                    raise SystemExit
            self._clock.tick(self.fps)

    def wait(self):
        """Keep the window open on the current frame until it is closed (X or Esc)."""
        if self.display is None:
            return
        while True:
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    self.close()
                    return
            self.display.blit(self.screen, (0, 0))
            pygame.display.flip()
            self._clock.tick(self.fps)

    def close(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        pygame.quit()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()