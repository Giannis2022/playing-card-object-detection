"""Evaluate YOLO weights on an explicitly selected split; optionally export ONNX."""
import argparse
from pathlib import Path
from dataset import prepare_yolo

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--split', choices=['val','test'], default='test')
    p.add_argument('--export-onnx', action='store_true')
    args = p.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.weights)
    metrics = model.val(data=str(prepare_yolo(args.data)), split=args.split, imgsz=640)
    print(metrics.results_dict)
    if args.export_onnx: print(model.export(format='onnx'))

if __name__ == '__main__': main()
