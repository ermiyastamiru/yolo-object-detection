"""Run object detection on an image, folder, video file or webcam.

    python detect.py --source bus.jpg
    python detect.py --source 0            # webcam
    python detect.py --source traffic.mp4 --classes person car
"""
import argparse
from collections import Counter

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="yolov8n.pt", help="pretrained or custom-trained weights")
    p.add_argument("--source", required=True)
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--classes", nargs="*", help="only keep these class names")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    model = YOLO(args.weights)
    class_ids = None
    if args.classes:
        name_to_id = {v: k for k, v in model.names.items()}
        class_ids = [name_to_id[c] for c in args.classes if c in name_to_id]

    source = int(args.source) if args.source.isdigit() else args.source
    totals = Counter()
    for result in model.predict(source, conf=args.conf, classes=class_ids, stream=True, save=True, show=args.show):
        counts = Counter(model.names[int(c)] for c in result.boxes.cls)
        totals.update(counts)
        print(result.path, dict(counts))
    print("\nTotal detections:", dict(totals))
    print("Annotated outputs saved under runs/detect/")


if __name__ == "__main__":
    main()
