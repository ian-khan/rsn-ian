from pathlib import Path
import getpass
from os import path as osp

ROOT_DIR = Path(__file__).resolve().parents[2]
USER = getpass.getuser()
OUTPUT_DIR = osp.join(ROOT_DIR,
                      'model_logs',
                      USER,
                      osp.split(osp.split(osp.realpath(__file__))[0])[1])
TEST_DIR = osp.join(OUTPUT_DIR, 'test_dir')
TENSORBOARD_DIR = osp.join(OUTPUT_DIR, 'tb_dir')

print("Paths in Config, originally:")
print("ROOT_DIR:".ljust(16), f"{ROOT_DIR}")
print("OUTPUT_DIR:".ljust(16), f"{OUTPUT_DIR}")
print("TEST_DIR:".ljust(16), f"{TEST_DIR}")
print("TENSORBOARD_DIR:".ljust(16), f"{TENSORBOARD_DIR}")

ROOT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(ROOT_DIR, 'work_dirs', Path(__file__).resolve().parent.name)
TEST_DIR = OUTPUT_DIR / 'test'
TENSORBOARD_DIR = OUTPUT_DIR / 'tensorboard'

print("\nPaths in Config, I want to modify to:")
print("ROOT_DIR:".ljust(16), f"{ROOT_DIR}")
print("OUTPUT_DIR:".ljust(16), f"{OUTPUT_DIR}")
print("TEST_DIR:".ljust(16), f"{TEST_DIR}")
print("TENSORBOARD_DIR:".ljust(16), f"{TENSORBOARD_DIR}")
