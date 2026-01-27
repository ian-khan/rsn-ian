from rsn_dataset.COCO.coco import COCODataset
from rsn_dataset.attribute import load_dataset
from easydict import EasyDict as edict
from pathlib import Path

class Config:
    DATASET = edict()
    DATASET.ROOT = Path("/data/ian/datasets/coco")

    DATASET.ANNOTATIONS = edict()
    DATASET.ANNOTATIONS.TRAIN = DATASET.ROOT / 'annotations/person_keypoints_train2017.json'
    DATASET.ANNOTATIONS.VAL = DATASET.ROOT / 'annotations/person_keypoints_val2017.json'

    DATASET.IMAGES = edict()
    DATASET.IMAGES.TRAIN = DATASET.ROOT / 'train2017'
    DATASET.IMAGES.VAL = DATASET.ROOT / 'val2017'

    DATASET.DETECTIONS = edict()
    DATASET.DETECTIONS.VAL = Path("/data/ian/remote_projects/mmpose/"
                                  "data/coco/person_detection_results/"
                                  "COCO_val2017_detections_AP_H_56_person.json")
    DATASET.DETECTIONS.TEST = Path("/data/ian/remote_projects/mmpose/data/"
                                   "coco/person_detection_results/"
                                   "COCO_test-dev2017_detections_AP_H_609_person.json")

cfg = Config()

attr = load_dataset("COCO")
attr.ROOT = cfg.DATASET.ROOT
attr.ANNOTATIONS = cfg.DATASET.ANNOTATIONS
attr.IMAGES = cfg.DATASET.IMAGES
attr.DETECTIONS = cfg.DATASET.DETECTIONS

dataset = COCODataset(attr, "train")
print("Train 2017 data samples:", dataset.data_num)

dataset = COCODataset(attr, "val")
print("Val 2017 data samples:", dataset.data_num)
