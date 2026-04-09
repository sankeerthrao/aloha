"""Tests for the episode manager module."""

import os

import h5py
import numpy as np
import pytest

from aloha_scripts.core.episode_manager import (
    EpisodeInfo,
    EpisodeManager,
    find_datasets,
    get_episode_metadata,
    export_episode_to_npz,
)


@pytest.fixture
def dataset_dir(tmp_path):
    """Create a temp directory with 3 episodes."""
    for idx in range(3):
        path = str(tmp_path / f"episode_{idx}.hdf5")
        with h5py.File(path, "w") as f:
            f.attrs["sim"] = False
            obs = f.create_group("observations")
            images = obs.create_group("images")
            images.create_dataset("cam_high", data=np.zeros((5, 480, 640, 3), dtype="uint8"))
            obs.create_dataset("qpos", data=np.random.randn(5, 14))
            obs.create_dataset("qvel", data=np.random.randn(5, 14))
            obs.create_dataset("effort", data=np.random.randn(5, 14))
            f.create_dataset("action", data=np.random.randn(5, 14))
    return str(tmp_path)


class TestEpisodeManager:
    def test_scan(self, dataset_dir):
        mgr = EpisodeManager(dataset_dir)
        episodes = mgr.scan()
        assert len(episodes) == 3

    def test_num_episodes(self, dataset_dir):
        mgr = EpisodeManager(dataset_dir)
        assert mgr.num_episodes == 3

    def test_get_episode(self, dataset_dir):
        mgr = EpisodeManager(dataset_dir)
        ep = mgr.get_episode(0)
        assert ep is not None
        assert ep.index == 0
        assert ep.num_timesteps == 5

    def test_next_index(self, dataset_dir):
        mgr = EpisodeManager(dataset_dir)
        assert mgr.next_index() == 3

    def test_next_index_empty(self, tmp_path):
        mgr = EpisodeManager(str(tmp_path))
        assert mgr.next_index() == 0

    def test_total_disk_usage(self, dataset_dir):
        mgr = EpisodeManager(dataset_dir)
        usage = mgr.total_disk_usage()
        assert usage > 0

    def test_total_timesteps(self, dataset_dir):
        mgr = EpisodeManager(dataset_dir)
        assert mgr.total_timesteps() == 15  # 3 * 5

    def test_summary(self, dataset_dir):
        mgr = EpisodeManager(dataset_dir)
        s = mgr.summary()
        assert isinstance(s, str)
        assert "3" in s

    def test_delete_episode(self, dataset_dir):
        mgr = EpisodeManager(dataset_dir)
        mgr.delete_episode(1)
        assert mgr.num_episodes == 2
        assert not os.path.exists(os.path.join(dataset_dir, "episode_1.hdf5"))

    def test_reindex(self, dataset_dir):
        mgr = EpisodeManager(dataset_dir)
        mgr.delete_episode(1)  # now have episodes 0, 2
        mgr.reindex()
        # After reindex: episodes 0, 1
        assert os.path.exists(os.path.join(dataset_dir, "episode_0.hdf5"))
        assert os.path.exists(os.path.join(dataset_dir, "episode_1.hdf5"))
        assert not os.path.exists(os.path.join(dataset_dir, "episode_2.hdf5"))


class TestFindDatasets:
    def test_find_datasets(self, dataset_dir):
        results = find_datasets(dataset_dir)
        assert len(results) >= 1
        assert dataset_dir in results or any(dataset_dir in r for r in results)

    def test_find_datasets_empty(self, tmp_path):
        results = find_datasets(str(tmp_path))
        assert len(results) == 0


class TestGetEpisodeMetadata:
    def test_metadata(self, dataset_dir):
        path = os.path.join(dataset_dir, "episode_0.hdf5")
        meta = get_episode_metadata(path)
        assert meta is not None
        assert meta["num_timesteps"] == 5
        assert "cam_high" in meta["camera_names"]

    def test_nonexistent_file(self, tmp_path):
        # Implementation raises FileNotFoundError for missing files
        with pytest.raises(FileNotFoundError):
            get_episode_metadata(str(tmp_path / "nope.hdf5"))


class TestExportToNpz:
    def test_export(self, dataset_dir):
        src = os.path.join(dataset_dir, "episode_0.hdf5")
        dst = os.path.join(dataset_dir, "episode_0.npz")
        export_episode_to_npz(src, dst)
        assert os.path.isfile(dst)
        data = np.load(dst)
        assert "qpos" in data
        assert "action" in data
        assert data["qpos"].shape == (5, 14)
