# encoding: utf-8
"""
@author: Yuanhao Cai
@date:  2020.03
"""
from pathlib import Path

import os, getpass
import os.path as osp
import argparse

from easydict import EasyDict as edict
from rsn_dataset.attribute import load_dataset
from rsn_cvpack.utils.pyt_utils import ensure_dir


class Config:
    """All commented fields were implemented by RSN author and modified by Ian"""
    # -------- Directory Config by Ian -------- #
    ROOT_DIR = Path(__file__).resolve().parents[2]
    EXP_NAME = Path(__file__).resolve().parent.name
    WORK_DIR = ROOT_DIR / 'work_dirs' / EXP_NAME
    TEST_DIR = WORK_DIR / 'test'
    TENSORBOARD_DIR = WORK_DIR / 'tensorboard'

    # Safety net
    OUTPUT_DIR = WORK_DIR

    # -------- Directoy Config -------- #
    # USER = getpass.getuser()
    # ROOT_DIR = os.environ['RSN_HOME']
    # OUTPUT_DIR = osp.join(ROOT_DIR, 'model_logs', USER,
    #         osp.split(osp.split(osp.realpath(__file__))[0])[1])
    # TEST_DIR = osp.join(OUTPUT_DIR, 'test_dir')
    # TENSORBOARD_DIR = osp.join(OUTPUT_DIR, 'tb_dir')

    # -------- Data Config -------- #
    DATALOADER = edict()
    DATALOADER.NUM_WORKERS = 4
    DATALOADER.ASPECT_RATIO_GROUPING = False
    DATALOADER.SIZE_DIVISIBILITY = 0

    DATASET = edict()
    DATASET.NAME = 'COCO'
    dataset = load_dataset(DATASET.NAME)
    DATASET.KEYPOINT = dataset.KEYPOINT

    INPUT = edict()
    INPUT.NORMALIZE = True
    INPUT.MEANS = [0.406, 0.456, 0.485] # bgr
    INPUT.STDS = [0.225, 0.224, 0.229]

    # edict will automatcally convert tuple to list, so ..
    INPUT_SHAPE = dataset.INPUT_SHAPE
    OUTPUT_SHAPE = dataset.OUTPUT_SHAPE

    # -------- Dataset Config by Ian -------- #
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

    # -------- Model Config -------- #
    MODEL = edict()

    MODEL.BACKBONE = 'Res-50'
    MODEL.UPSAMPLE_CHANNEL_NUM = 256
    MODEL.STAGE_NUM = 1
    MODEL.OUTPUT_NUM = DATASET.KEYPOINT.NUM

    MODEL.DEVICE = 'cuda'

    MODEL.WEIGHT = None

    # -------- Training Config -------- #
    SOLVER = edict()
    # SOLVER.BASE_LR = 5e-4
    # SOLVER.CHECKPOINT_PERIOD = 2400
    SOLVER.GAMMA = 0.5
    # SOLVER.IMS_PER_GPU = 32
    # SOLVER.MAX_ITER = 96000
    SOLVER.MOMENTUM = 0.9
    SOLVER.OPTIMIZER = 'Adam'
    SOLVER.WARMUP_FACTOR = 0.1
    # SOLVER.WARMUP_ITERS = 2400
    SOLVER.WARMUP_METHOD = 'linear'
    SOLVER.WEIGHT_DECAY = 1e-5 
    SOLVER.WEIGHT_DECAY_BIAS = 0

    LOSS = edict()
    LOSS.OHKM = True
    LOSS.TOPK = 8
    LOSS.COARSE_TO_FINE = True

    RUN_EFFICIENT = False

    # -------- Training Config by Ian-------- #
    SOLVER.IMS_PER_GPU = 192

    SOLVER.BASE_TOTAL_BATCH_SIZE = 384
    SOLVER.BASE_LR = 4e-3
    SOLVER.BASE_MAX_ITER = 140000
    SOLVER.BASE_CHECKPOINT_PERIOD = 2400
    SOLVER.BASE_WARMUP_ITERS = 2400

    SOLVER.LOG_INTERVAL = 50

    # -------- Test Config -------- #
    TEST = dataset.TEST
    TEST.IMS_PER_GPU = 32 


config = Config()
cfg = config


def link_log_dir():
    if not osp.exists('./log'):
        ensure_dir(config.OUTPUT_DIR)
        cmd = 'ln -s ' + str(config.OUTPUT_DIR) + ' log'
        os.system(cmd)


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
            '-log', '--linklog', default=False, action='store_true')
    return parser


if __name__ == '__main__':
    parser = make_parser()
    args = parser.parse_args()
    if args.linklog:
        link_log_dir()
