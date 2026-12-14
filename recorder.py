"""
recorder.py - save any engine animation as a video. Use it in every script.

"""
import argparse
import os
import shutil
import subprocess
import sys
import time

AUTO = "__auto__"


class Options:
    def __init__(self, save, preview):
        self.save, self.preview = save, preview


def options(default_name=None):
    """Read --save [FILE] and --watch from the command line."""
    p = argparse.ArgumentParser(description="Run the animation live, or save it as a video.")
    p.add_argument("--save", nargs="?", const=AUTO, metavar="FILE",
                   help="save a video (default file: renders/<script name>.mp4)")
    p.add_argument("--watch", action="store_true", help="with --save: also show the live window")
    a = p.parse_args()
    name = default_name or os.path.splitext(os.path.basename(sys.argv[0]))[0]
    save = None if a.save is None else (os.path.join("renders", name + ".mp4") if a.save == AUTO else a.save)
    return Options(save, preview=(save is None or a.watch))


def _unique(path):
    root, ext = os.path.splitext(path)
    k, out = 2, path
    while os.path.exists(out):
        out, k = f"{root}_{k}{ext}", k + 1
    return out


class Recorder:
    """Context manager that records every frame the window captures. path=None: does nothing."""

    def __init__(self, win, path=None, overwrite=False, crf=18, reencode=True, quiet=False):
        self.win, self.path, self.crf, self.reencode, self.quiet = win, path, crf, reencode, quiet
        self.overwrite, self.active, self.frames, self.final = overwrite, False, 0, None
        self._capture = None

    def __enter__(self):
        if self.path:
            self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def start(self):
        folder = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(folder, exist_ok=True)
        self.final = self.path if self.overwrite else _unique(self.path)
        self._raw = os.path.splitext(self.final)[0] + "_raw.mp4"
        self.win.open_video(self._raw)
        if self.win._writer is None or not self.win._writer.isOpened():
            raise RuntimeError("Could not open the video writer (check the folder and the codec).")
        self._t0, self.frames, self.active = time.time(), 0, True
        self._capture = self.win.capture

        def capture():
            self._capture()
            self.frames += 1
            if not self.quiet and self.frames % self.win.fps == 0:
                print(f"\rrecording... {self.frames / self.win.fps:6.1f} s of video", end="", flush=True)
        self.win.capture = capture

    def stop(self):
        """Finish and save the video. Safe to call more than once."""
        if not self.active:
            return
        self.active = False
        self.win.capture = self._capture
        if self.win._writer is not None:
            self.win._writer.release()
            self.win._writer = None
        ffmpeg = shutil.which("ffmpeg") if self.reencode else None
        if ffmpeg:
            r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", self._raw,
                                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(self.crf),
                                "-movflags", "+faststart", self.final], capture_output=True)
            if r.returncode == 0:
                os.remove(self._raw)
            else:
                ffmpeg = None
        if not ffmpeg:
            os.replace(self._raw, self.final)
        if not self.quiet:
            mb = os.path.getsize(self.final) / 1e6
            note = "" if ffmpeg else "  (install ffmpeg for a smaller, more compatible file)"
            print(f"\rSaved {self.final}  -  {self.frames / self.win.fps:.1f} s, {self.frames} frames, "
                  f"{mb:.1f} MB, rendered in {time.time() - self._t0:.0f} s{note}")