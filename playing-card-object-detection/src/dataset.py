"""Download historical dataset versions without embedding credentials."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = json.loads((ROOT / 'configs/experiments.json').read_text())

def download(variant, model, destination):
    from dotenv import load_dotenv
    from roboflow import Roboflow
    load_dotenv(ROOT / '.env')
    cfg = VARIANTS[variant]
    key = os.environ.get('ROBOFLOW_API_KEY')
    if not key:
        raise RuntimeError('Set ROBOFLOW_API_KEY in your environment or .env file.')
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    project = Roboflow(api_key=key).workspace(cfg['workspace']).project(cfg[model])
    return Path(project.version(cfg['version']).download('yolov8' if model == 'yolo' else 'coco', location=str(destination)).location)

def prepare_yolo(directory):
    import yaml
    directory = Path(directory).resolve()
    path = directory / 'data.yaml'
    data = yaml.safe_load(path.read_text())
    data['path'] = str(directory)
    for key, split in [('train','train'),('val','valid'),('test','test')]:
        images = directory / split / 'images'
        if not images.is_dir():
            raise FileNotFoundError(images)
        data[key] = str(images)
    output = directory / 'data.portable.yaml'
    output.write_text(yaml.safe_dump(data, sort_keys=False))
    return output

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', choices=VARIANTS, required=True)
    p.add_argument('--model', choices=['yolo','detr'], required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    print(download(args.variant, args.model, args.output))
