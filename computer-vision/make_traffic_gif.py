"""
Create a short annotated GIF from one of the local traffic videos.

The videos are too large to commit, so this script turns a few seconds of one
video into a lightweight GIF that GitHub can display in the notebook.
It uses the same YOLO model and the same recommendation rules as
traffic-analysis-and-recommendation-system.ipynb.

Run from the computer-vision folder:
    python make_traffic_gif.py
    python make_traffic_gif.py --video files/videos/traffic/traffic_vid_3.mp4 --seconds 6
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
from PIL import Image
from ultralytics import YOLO

CLASSES = ["person", "bicycle", "car", "bus", "motorcycle"]


def recommend(object_counts):
    """Same rules as process_frame() in the notebook."""
    vehicles = sum(count for name, count in object_counts.items() if name != "person")
    pedestrians = object_counts["person"]

    if vehicles > 10:
        return "Traffic Sign: Green (Allow cars to pass)", (0, 255, 0)
    if vehicles > 0 and pedestrians > 5:
        return "Traffic Sign: Yellow (Prepare to stop)", (0, 255, 255)
    if pedestrians > 0:
        return "Traffic Sign: Red (Stop for pedestrians)", (0, 0, 255)
    return "Traffic Sign: Yellow (Prepare to stop)", (0, 255, 255)


def annotate(frame, results):
    names = [results.names[int(i)] for i in results.boxes.cls]
    message, colour = recommend(Counter(names))

    h, w = frame.shape[:2]
    scale = w / 1280  # keep text readable on any video size
    cv2.rectangle(frame, (0, 0), (w, int(70 * scale)), (0, 0, 0), -1)
    cv2.putText(frame, f"Recommendation: {message}", (int(12 * scale), int(48 * scale)),
                cv2.FONT_HERSHEY_COMPLEX, 1.0 * scale, colour, max(1, int(2 * scale)), cv2.LINE_AA)

    for box, cls in zip(results.boxes.xyxy, results.boxes.cls):
        name = results.names[int(cls)]
        if name in CLASSES:
            x1, y1, x2, y2 = box.cpu().numpy().astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), max(1, int(2 * scale)))
            cv2.putText(frame, name, (x1, max(y1 - 5, 0)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6 * scale, (125, 246, 55), max(1, int(2 * scale)), cv2.LINE_AA)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default="files/videos/traffic/traffic_vid_4.mp4")
    parser.add_argument("--out", default="files/images/traffic/traffic_analysis_demo.gif")
    parser.add_argument("--seconds", type=float, default=5, help="length of the clip to convert")
    parser.add_argument("--start", type=float, default=0, help="start time in seconds")
    parser.add_argument("--fps", type=int, default=8, help="frames per second in the GIF")
    parser.add_argument("--width", type=int, default=640, help="GIF width in pixels")
    args = parser.parse_args()

    model = YOLO("yolov8n.pt")
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, round(video_fps / args.fps))
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)
    max_frames = int(args.seconds * video_fps)

    frames = []
    for i in range(max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        if i % step:
            continue
        results = model(frame, verbose=False)[0]
        frame = annotate(frame, results)
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (args.width, int(h * args.width / w)), interpolation=cv2.INTER_AREA)
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()

    if not frames:
        raise SystemExit("No frames were read from the video.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    palette = frames[0].quantize(colors=128)
    gif_frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    gif_frames[0].save(out, save_all=True, append_images=gif_frames[1:],
                       duration=int(1000 / args.fps), loop=0)
    print(f"Saved {len(frames)} frames to {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
