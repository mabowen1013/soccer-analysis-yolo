"""Generate a small demo GIF from output_videos/output_video.avi for the README."""

import os

import cv2
import imageio.v2 as imageio

SOURCE = "output_videos/output_video.avi"
TARGET = "assets/demo.gif"

START_FRAME = 50          # skip first ~2s of initialization
NUM_OUTPUT_FRAMES = 60    # ~6s of GIF at 10 fps
FRAME_STRIDE = 3          # sample every 3rd source frame (24 fps -> 8 fps)
TARGET_WIDTH = 640
GIF_FPS = 10


def main():
    if not os.path.exists(SOURCE):
        raise SystemExit(f"Source video not found: {SOURCE}. Run main.py first.")

    os.makedirs(os.path.dirname(TARGET), exist_ok=True)

    cap = cv2.VideoCapture(SOURCE)
    cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    target_h = int(src_h * TARGET_WIDTH / src_w)

    frames = []
    grabbed = 0
    idx = 0
    while grabbed < NUM_OUTPUT_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % FRAME_STRIDE == 0:
            frame = cv2.resize(frame, (TARGET_WIDTH, target_h), interpolation=cv2.INTER_AREA)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            grabbed += 1
        idx += 1
    cap.release()

    imageio.mimsave(TARGET, frames, fps=GIF_FPS, loop=0)
    size_mb = os.path.getsize(TARGET) / (1024 * 1024)
    print(f"Wrote {TARGET}: {len(frames)} frames, {TARGET_WIDTH}x{target_h}, {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
