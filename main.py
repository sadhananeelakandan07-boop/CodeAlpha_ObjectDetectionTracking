import argparse

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 detection with Deep SORT tracking")
    parser.add_argument("--source", default="0", help="webcam index or video file path")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--save", help="optional output video, e.g. output.mp4")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {args.source}")

    model = YOLO("yolov8n.pt")  # downloaded automatically on first run
    tracker = DeepSort(max_age=30)
    writer = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detections = []
        for box in model(frame, conf=args.conf, verbose=False)[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            label = model.names[int(box.cls[0])]
            detections.append(([x1, y1, x2 - x1, y2 - y1], float(box.conf[0]), label))

        for track in tracker.update_tracks(detections, frame=frame):
            if not track.is_confirmed() or track.time_since_update > 0:
                continue
            x1, y1, x2, y2 = map(int, track.to_ltrb())
            text = f"{track.get_det_class()} ID {track.track_id}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, text, (x1, max(y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if args.save:
            if writer is None:
                h, w = frame.shape[:2]
                fps = cap.get(cv2.CAP_PROP_FPS) or 20
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)

        if not args.no_show:
            cv2.imshow("Detection and Tracking (press q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
