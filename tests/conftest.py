import pytest
import numpy as np
import tempfile
import os
from aloha_scripts.core.config import AlohaConfig, GripperLimits, SafetyLimits


@pytest.fixture
def default_config():
    return AlohaConfig()


@pytest.fixture
def tmp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def sample_qpos():
    """14-dim joint positions (6 joints + 1 gripper per arm x 2)."""
    return np.array([0.0, -0.96, 1.16, 0.0, -0.3, 0.0, 0.5,
                     0.0, -0.96, 1.16, 0.0, -0.3, 0.0, 0.5])


@pytest.fixture
def sample_action():
    return np.array([0.1, -0.9, 1.2, 0.05, -0.25, 0.05, 0.6,
                     0.1, -0.9, 1.2, 0.05, -0.25, 0.05, 0.6])
