"""Stand-in for PyTorch, so the tests need no GPU, model or download.

Only the parts the renamer touches exist here. Attribute names match real PyTorch, so a
misspelled one fails in the tests as it would for a user.
"""

import contextlib
import types

__version__ = "stand-in"
float16 = "float16"
float32 = "float32"
version = types.SimpleNamespace(cuda="stand-in")


def is_tensor(_value):
    return False


@contextlib.contextmanager
def inference_mode():
    yield


class _DeviceProperties:
    total_memory = 24 * 1024**3


class cuda:  # noqa: N801 (mirrors torch.cuda)
    available = False

    @classmethod
    def is_available(cls):
        return cls.available

    @staticmethod
    def empty_cache():
        pass

    @staticmethod
    def get_device_name(_index):
        return "Stand-in GPU"

    @staticmethod
    def get_device_properties(_index):
        return _DeviceProperties()
