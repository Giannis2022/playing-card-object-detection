"""Portable YOLOv8 training workflow; settings are explicit for new runs."""
import argparse
from pathlib import Path
from dataset import prepare_yolo

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--lr', type=float, default=None, help='Omit for original notebook behavior; use 0.0001 for report setting')
    p.add_argument('--device', default=None)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--name', default='yolo-benchmark')
    args = p.parse_args()
    from ultralytics import YOLO
    options = dict(data=str(prepare_yolo(args.data)), epochs=args.epochs, batch=args.batch, imgsz=640, seed=args.seed, project='runs', name=args.name)
    if args.lr is not None: options.update(lr0=args.lr, optimizer='AdamW')
    if args.device is not None: options['device'] = args.device
    model = YOLO('yolov8n.pt')
    model.train(**options)
    print('Training artifacts:', model.trainer.save_dir)

if __name__ == '__main__': main()
