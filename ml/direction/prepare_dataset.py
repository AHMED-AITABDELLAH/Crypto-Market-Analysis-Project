"""Compatibility imports for direction dataset construction."""

from ml.training.direction_data import make_direction_dataset
from ml.targets.direction_target import CLASS_TO_INT, make_labels

__all__ = ["CLASS_TO_INT", "make_labels", "make_direction_dataset"]
