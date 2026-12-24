"""CodeAlpha AI Internship - Task 4: Object Detection and Tracking.

YOLOv8 (pre-trained) detects objects in every frame, Deep SORT tracks them,
and OpenCV shows the result with labels and tracking IDs in real time.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Object detection and tracking (YOLOv8 + Deep SORT)")
    p.add_argument("--source", default="0",
                   help="0 for webcam (default), or path to a video file")
    p.add_argument("--model", default="yolov8n.pt",
                   help="YOLO weights (downloaded automatically on first run)")
    p.add_argument("--conf", type=float, default=0.4, help="detection confidence threshold")
    p.add_argument("--classes", nargs="*", default=None,
                   help="only track these classes, e.g. --classes person car")
    p.add_argument("--save", default=None, help="save output video, e.g. --save output.mp4")
    p.add_argument("--no-show", action="store_true", help="do not open a display window")
    return p.parse_args()


def open_source(source):
    if source.isdigit():
        index = int(source)
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(index)
        if not cap.isOpened():
            sys.exit(f"Could not open webcam {index}. Close other apps using the camera, or try --source 1.")
    else:
        if not Path(source).is_file():
            sys.exit(f"Video file not found: {source}")
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            sys.exit(f"Could not read video file: {source}")
    return cap


def color_for(track_id):
    """Stable, distinct colour for each tracking ID (BGR)."""
    t = int(track_id) if str(track_id).isdigit() else abs(hash(track_id))
    return ((37 * t) % 200 + 55, (91 * t) % 200 + 55, (153 * t) % 200 + 55)


def draw_label(frame, text, x1, y1, color):
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    top = max(y1 - th - base - 4, 0)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + base + 4), color, -1)
    cv2.putText(frame, text, (x1 + 3, top + th + 1), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def main():
    args = parse_args()
    model = YOLO(args.model)
    names = model.names  # {class_id: class_name}

    class_ids = None
    if args.classes:
        lookup = {name.lower(): cid for cid, name in names.items()}
        unknown = [c for c in args.classes if c.lower() not in lookup]
        if unknown:
            sys.exit(f"Unknown class(es): {', '.join(unknown)}. Example classes: person, car, dog, bottle, cell phone")
        class_ids = [lookup[c.lower()] for c in args.classes]

    tracker = DeepSort(max_age=30, n_init=3)
    cap = open_source(args.source)

    writer = None
    if args.save:
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, size)

    seen_ids = set()
    prev = time.time()
    print("Running... press 'q' or Esc in the video window to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break  # end of video file or camera stopped

        # 1) Detect objects with YOLO
        result = model(frame, conf=args.conf, classes=class_ids, verbose=False)[0]
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            detections.append(([x1, y1, x2 - x1, y2 - y1], float(box.conf[0]), names[int(box.cls[0])]))

        # 2) Track them with Deep SORT
        tracks = tracker.update_tracks(detections, frame=frame)

        # 3) Draw boxes, labels and tracking IDs
        for track in tracks:
            if not track.is_confirmed() or track.time_since_update > 0:
                continue
            x1, y1, x2, y2 = map(int, track.to_ltrb())
            color = color_for(track.track_id)
            seen_ids.add(track.track_id)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            draw_label(frame, f"ID {track.track_id} {track.get_det_class()}", x1, y1, color)

        now = time.time()
        fps = 1.0 / max(now - prev, 1e-6)
        prev = now
        cv2.putText(frame, f"FPS: {fps:.1f}   Unique objects: {len(seen_ids)}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

        if writer:
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("Object Detection and Tracking", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    cap.release()
    if writer:
        writer.release()
        print(f"Saved: {args.save}")
    if not args.no_show:
        cv2.destroyAllWindows()
    print(f"Done. Unique objects tracked: {len(seen_ids)}")


if __name__ == "__main__":
    main()
