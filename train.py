"""Fine-tune YOLO on a custom dataset in YOLO format.

    python train.py --data data/custom.yaml --epochs 50
"""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="coco8.yaml", help="dataset yaml (coco8 is a tiny demo set)")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()

    model = YOLO(args.model)  # start from COCO-pretrained weights (transfer learning)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, patience=10, plots=True)
    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.3f}   mAP50-95: {metrics.box.map:.3f}")
    model.export(format="onnx")  # deployable artifact


if __name__ == "__main__":
    main()
