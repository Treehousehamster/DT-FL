import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.train_utils import TrainConfig
from health_model.model import HealthClassifier
import main as train_main


_original_init = TrainConfig.__init__


def _patched_init(self):
    _original_init(self)
    self.num_episodes = 3
    self.max_steps_per_episode = 20
    self.batch_size = 8
    self.log_interval = 1
    self.save_interval = 1000


TrainConfig.__init__ = _patched_init
HealthClassifier._print_model_info = lambda self: None


if __name__ == "__main__":
    start = time.time()
    train_main.train()
    end = time.time()
    print(f"VALIDATE_3X20_DURATION_SEC={end - start:.2f}")
