# YOLO Object Detection

Object detection with **Ultralytics YOLOv8**: run pretrained models on images, video or a webcam, and fine-tune on your own dataset.

## Features
- Detect on an image, a folder, a video file or a webcam (--source 0)
- Filter by class name and confidence; per-frame and total counts
- Transfer learning from COCO weights on a custom YOLO-format dataset
- Reports mAP50 / mAP50-95 and exports to **ONNX** for deployment

## Quickstart
```bash
pip install -r requirements.txt
python detect.py --source https://ultralytics.com/images/bus.jpg
python detect.py --source 0 --show                    # webcam
python detect.py --source traffic.mp4 --classes person car bus
```

## Train on your own data
1. Label images (e.g. with Label Studio or CVAT) and export in YOLO format
2. Edit data/custom.yaml (example classes: minibus taxi, bajaj, bus, pedestrian for Addis Ababa street scenes)
3. Train:
```bash
python train.py --data data/custom.yaml --epochs 50
```

Try the pipeline first on the tiny built-in demo set: python train.py --data coco8.yaml --epochs 3

## Roadmap
- [ ] Object tracking (ByteTrack) and line-crossing counts
- [ ] Streamlit demo app
