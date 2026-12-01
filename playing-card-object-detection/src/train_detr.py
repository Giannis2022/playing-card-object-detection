"""Prepare Roboflow COCO data and invoke a separately installed upstream DETR checkout."""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

def prepare_coco(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Use separate source and output directories.')
    if output.exists():
        raise FileExistsError(output)
    # Validate before copying; retain the original category IDs for the historical COCO head.
    for split in ('train','valid','test'):
        annotation = source / split / '_annotations.coco.json'
        data = json.loads(annotation.read_text())
        if any(not 0 <= c['id'] < 91 for c in data['categories']):
            raise ValueError('Category IDs exceed the upstream COCO classifier capacity.')
        for entry in data['images']:
            name = Path(entry['file_name'])
            if name.is_absolute() or '..' in name.parts or not (source / split / name).is_file():
                raise ValueError(f'Invalid image path: {name}')
    (output / 'annotations').mkdir(parents=True)
    for split, target in [('train','train2017'),('valid','val2017'),('test','test2017')]:
        shutil.copytree(source / split, output / target, ignore=shutil.ignore_patterns('_annotations.coco.json'))
        shutil.copyfile(source / split / '_annotations.coco.json', output / 'annotations' / f'instances_{target}.json')
    return output

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True, help='Trusted upstream DETR R50 checkpoint')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch', type=int, default=5)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    upstream = args.upstream.resolve()
    if not (upstream / 'main.py').is_file(): raise FileNotFoundError(upstream / 'main.py')
    if not args.weights.is_file(): raise FileNotFoundError(args.weights)
    data = prepare_coco(args.data, args.prepared)
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, 'main.py', '--epochs', str(args.epochs), '--batch_size', str(args.batch), '--lr', '0.0001', '--lr_backbone', '0.0001', '--coco_path', str(data), '--resume', str(args.weights.resolve()), '--output_dir', str(output), '--device', args.device], cwd=upstream, check=True)

if __name__ == '__main__': main()
