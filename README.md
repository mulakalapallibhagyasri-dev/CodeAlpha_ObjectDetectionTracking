# CodeAlpha_ObjectDetectionTracking

CodeAlpha AI Internship - Task 4: Object Detection and Tracking.

Real-time object detection with a pre-trained **YOLOv8** model and multi-object tracking with **Deep SORT**. Each detected object gets a bounding box, a class label and a tracking ID that stays the same as the object moves.

## How it works
1. OpenCV reads frames from the webcam or a video file.
2. YOLOv8 detects objects in each frame (80 COCO classes: person, car, dog, bottle ...).
3. Deep SORT matches detections across frames and assigns tracking IDs.
4. OpenCV draws boxes, labels (`ID 3 person`), FPS and the number of unique objects.

## Run it
Windows: double-click `run.bat` (webcam). The first run installs packages and downloads the YOLO weights (internet needed).

Manually:
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python detect_track.py                          # webcam
python detect_track.py --source video.mp4       # video file
python detect_track.py --source video.mp4 --save output.mp4
python detect_track.py --classes person car     # track only some classes
```
Press `q` or `Esc` to quit.

## Options
| Option | Meaning |
|---|---|
| `--source` | `0` webcam (default) or a video file path |
| `--model` | YOLO weights, default `yolov8n.pt` (use `yolov8s.pt` for better accuracy) |
| `--conf` | confidence threshold, default 0.4 |
| `--classes` | only these classes |
| `--save` | write the annotated video to a file |
| `--no-show` | no display window |

## Tech
Python, OpenCV, Ultralytics YOLOv8, deep-sort-realtime
