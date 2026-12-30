"""Fit one model on the complete density pairs from PIC 1."""

from threadpoolctl import threadpool_limits

from src.pic1 import CHECKPOINT, ROOT
from src.shared import Shared


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        model = Shared.from_pic1(retrain=True)
        print(f"Fitted on {model.state['n_train']} pressure pairs.")
        print(f"Saved {CHECKPOINT.relative_to(ROOT)}")
