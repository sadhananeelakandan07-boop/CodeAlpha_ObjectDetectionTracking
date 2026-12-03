# Object Detection and Tracking

Real-time detection with tracking IDs. Use Python 3.10-3.12.

## Run

```
pip install -r requirements.txt
python main.py                      # webcam
python main.py --source video.mp4   # video file
```

## How it works

OpenCV reads frames, pretrained YOLOv8n detects objects, and Deep SORT assigns IDs across frames.
