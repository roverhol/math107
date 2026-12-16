"""
capstone_preprocess.py -- turn a short video into grayscale frames.

You do NOT need to edit this file.

Run on a laptop:   python capstone_preprocess.py my_clip.mp4
Run in Colab:      upload my_clip.mp4 (Files panel on the left), upload this file, then
                   !python capstone_preprocess.py my_clip.mp4

Needs numpy, scipy, pillow, and opencv-python. Colab already has them. On a laptop:
    pip install numpy scipy pillow opencv-python

What it does, step by step:
  1. Reads the video.
  2. Keeps about 15 frames per second, for at most 2 seconds (so T <= 30 frames).
  3. Converts each frame to grayscale (one number per pixel).
  4. Shrinks each frame so its longest side is at most 256 pixels.
  5. Divides by 255 so every pixel is a number between 0 (black) and 1 (white).

It creates three files in the current folder:
  frames.npy    all T frames, shape (T, m, n)             -> Python: np.load("frames.npy")
  frames.mat    the same frames, variable F, shape (m, n, T) -> Octave: load("frames.mat")
  original.gif  the clip you are about to compress, so you can watch it
"""

import sys

import cv2
import numpy as np
from PIL import Image
from scipy.io import savemat

MAX_SIDE = 256      # longest side of a frame, in pixels, after shrinking
MAX_SECONDS = 2.0   # use at most this much of the clip
OUT_FPS = 15        # frames per second that we keep


def load_frames(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open the video: {path}")

    in_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(in_fps / OUT_FPS)))     # keep every step-th frame
    max_frames = int(MAX_SECONDS * OUT_FPS)

    frames = []
    i = 0
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % step == 0:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            scale = min(1.0, MAX_SIDE / max(h, w))
            if scale < 1.0:
                new_size = (int(round(w * scale)), int(round(h * scale)))
                gray = cv2.resize(gray, new_size, interpolation=cv2.INTER_AREA)
            frames.append(gray.astype(np.float64) / 255.0)
        i += 1
    cap.release()
    return np.stack(frames) if frames else None


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python capstone_preprocess.py my_clip.mp4")

    frames = load_frames(sys.argv[1])
    if frames is None or frames.shape[0] < 3:
        raise SystemExit("Need at least 3 frames. Try a longer clip.")

    T, m, n = frames.shape
    np.save("frames.npy", frames)
    savemat("frames.mat", {"F": np.transpose(frames, (1, 2, 0))}, do_compression=True)

    gifs = [Image.fromarray((255 * f).astype(np.uint8)) for f in frames]
    gifs[0].save("original.gif", save_all=True, append_images=gifs[1:],
                 duration=int(1000 / OUT_FPS), loop=0)

    print(f"Saved {T} frames of size {m} x {n}")
    print(f"Pixel values run from {frames.min():.3f} to {frames.max():.3f}")
    print(f"Full storage for the clip: T*m*n = {T * m * n} numbers")
    print("Files: frames.npy, frames.mat, original.gif")


if __name__ == "__main__":
    main()
