import inspect
from argparse import Namespace

import pytest

from ocrzoo.data.datasets.dataset import MNISTDataset, get_dataset


def test_get_dataset_takes_args():
    assert get_dataset(Namespace(dataset="MNIST")) is MNISTDataset


def test_get_dataset_rejects_unknown():
    with pytest.raises(ValueError, match="not available"):
        get_dataset(Namespace(dataset="nope"))


def test_mnist_downloadable_on_class():
    # setup_directories() checks the class, not an instance
    assert MNISTDataset.downloadable is True


def test_mnist_accepts_split_and_augmentation():
    params = inspect.signature(MNISTDataset.__init__).parameters
    assert {"split", "use_augmentation"} <= params.keys()
