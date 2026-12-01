import sys
import json
from pathlib import Path
import pytest
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from dataset import VARIANTS, prepare_yolo
from train_detr import prepare_coco

def test_variants():
    assert set(VARIANTS) == {'original','lite','medium','high'}
    assert VARIANTS['original']['version'] == 10

def test_yolo_paths(tmp_path):
    for split in ('train','valid','test'): (tmp_path / split / 'images').mkdir(parents=True)
    (tmp_path / 'data.yaml').write_text('names: [card]\nnc: 1\n')
    cfg = yaml.safe_load(prepare_yolo(tmp_path).read_text())
    assert cfg['val'] == str(tmp_path / 'valid/images')
    assert 'train' not in yaml.safe_load((tmp_path / 'data.yaml').read_text())

def test_coco_copy(tmp_path):
    source = tmp_path / 'raw'
    for split in ('train','valid','test'):
        d = source / split; d.mkdir(parents=True)
        (d / 'card.jpg').write_bytes(b'fixture')
        (d / '_annotations.coco.json').write_text(json.dumps({'images':[{'file_name':'card.jpg'}],'categories':[{'id':1}]}))
    out = prepare_coco(source,tmp_path / 'prepared')
    assert (out / 'val2017/card.jpg').exists()
    assert (out / 'annotations/instances_val2017.json').exists()
    assert (source / 'valid/_annotations.coco.json').exists()
    with pytest.raises(FileExistsError): prepare_coco(source,out)
