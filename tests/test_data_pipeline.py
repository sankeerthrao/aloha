"""Tests for the data pipeline module."""

import os
import tempfile

import h5py
import numpy as np
import pytest

from aloha_scripts.core.data_pipeline import (
    DatasetStatistics,
    EpisodeDataset,
    EpisodeWriter,
    validate_episode,
    merge_episodes,
    convert_dataset_compression,
)


@pytest.fixture
def sample_episode(tmp_path):
    """Create a small sample episode HDF5 file."""
    path = str(tmp_path / "episode_0.hdf5")
    max_ts = 10
    cam_names = ["cam_high", "cam_low"]

    with h5py.File(path, "w", rdcc_nbytes=1024 ** 2) as root:
        root.attrs["sim"] = False
        obs = root.create_group("observations")
        images = obs.create_group("images")
        for cam in cam_names:
            images.create_dataset(cam, data=np.random.randint(0, 255, (max_ts, 480, 640, 3), dtype="uint8"))
        obs.create_dataset("qpos", data=np.random.randn(max_ts, 14))
        obs.create_dataset("qvel", data=np.random.randn(max_ts, 14))
        obs.create_dataset("effort", data=np.random.randn(max_ts, 14))
        root.create_dataset("action", data=np.random.randn(max_ts, 14))

    return path


@pytest.fixture
def sample_dataset_dir(tmp_path):
    """Create a directory with 3 small episodes."""
    cam_names = ["cam_high"]
    max_ts = 5
    for idx in range(3):
        path = str(tmp_path / f"episode_{idx}.hdf5")
        with h5py.File(path, "w") as root:
            root.attrs["sim"] = False
            obs = root.create_group("observations")
            images = obs.create_group("images")
            for cam in cam_names:
                images.create_dataset(cam, data=np.random.randint(0, 255, (max_ts, 480, 640, 3), dtype="uint8"))
            obs.create_dataset("qpos", data=np.random.randn(max_ts, 14))
            obs.create_dataset("qvel", data=np.random.randn(max_ts, 14))
            obs.create_dataset("effort", data=np.random.randn(max_ts, 14))
            root.create_dataset("action", data=np.random.randn(max_ts, 14))
    return str(tmp_path)


class TestEpisodeDataset:
    def test_open_and_read(self, sample_episode):
        ds = EpisodeDataset(sample_episode)
        assert len(ds) == 10
        meta = ds.get_metadata()
        assert meta["num_timesteps"] == 10
        assert "cam_high" in meta["camera_names"]
        ds.close()

    def test_context_manager(self, sample_episode):
        with EpisodeDataset(sample_episode) as ds:
            assert len(ds) == 10
            step = ds.get_timestep(0)
            assert "qpos" in step
            assert step["qpos"].shape == (14,)

    def test_get_timestep_values(self, sample_episode):
        with EpisodeDataset(sample_episode) as ds:
            step = ds.get_timestep(5)
            assert "action" in step
            assert "qvel" in step
            assert step["action"].shape == (14,)


class TestEpisodeWriter:
    def test_write_and_read_back(self, tmp_path):
        path = str(tmp_path / "test_write.hdf5")
        max_ts = 5
        cam_names = ["cam_high"]

        writer = EpisodeWriter(path, max_timesteps=max_ts, camera_names=cam_names)
        for t in range(max_ts):
            writer.add_timestep(
                qpos=np.zeros(14),
                qvel=np.zeros(14),
                effort=np.zeros(14),
                action=np.ones(14) * t,
                images={"cam_high": np.zeros((480, 640, 3), dtype="uint8")},
            )
        writer.finalize(sim=False)

        # Read back
        with h5py.File(path, "r") as f:
            assert f["/action"].shape == (max_ts, 14)
            np.testing.assert_allclose(f["/action"][2], np.ones(14) * 2)
            assert f.attrs["sim"] == False

    def test_writer_context_manager(self, tmp_path):
        path = str(tmp_path / "test_ctx.hdf5")
        with EpisodeWriter(path, max_timesteps=3, camera_names=["cam_high"]) as writer:
            for t in range(3):
                writer.add_timestep(
                    qpos=np.zeros(14), qvel=np.zeros(14),
                    effort=np.zeros(14), action=np.zeros(14),
                    images={"cam_high": np.zeros((480, 640, 3), dtype="uint8")},
                )
            writer.finalize()
        assert os.path.isfile(path)


class TestValidateEpisode:
    def test_valid_episode(self, sample_episode):
        is_valid, issues = validate_episode(sample_episode)
        assert is_valid, f"Unexpected issues: {issues}"

    def test_nonexistent_file(self, tmp_path):
        is_valid, issues = validate_episode(str(tmp_path / "nonexistent.hdf5"))
        assert not is_valid
        assert any("not found" in i.lower() or "exist" in i.lower() or "no such" in i.lower() for i in issues)

    def test_corrupt_file(self, tmp_path):
        path = str(tmp_path / "corrupt.hdf5")
        with open(path, "w") as f:
            f.write("not an hdf5 file")
        is_valid, issues = validate_episode(path)
        assert not is_valid

    def test_missing_dataset(self, tmp_path):
        path = str(tmp_path / "incomplete.hdf5")
        with h5py.File(path, "w") as f:
            f.attrs["sim"] = False
            # Missing observations and action
        is_valid, issues = validate_episode(path)
        assert not is_valid
        assert len(issues) > 0


class TestDatasetStatistics:
    def test_from_directory(self, sample_dataset_dir):
        stats = DatasetStatistics.from_directory(sample_dataset_dir)
        assert stats.num_episodes == 3
        assert stats.total_timesteps == 15  # 3 episodes * 5 timesteps

    def test_summary(self, sample_dataset_dir):
        stats = DatasetStatistics.from_directory(sample_dataset_dir)
        summary = stats.summary()
        assert isinstance(summary, str)
        assert "3" in summary  # num episodes


class TestMergeEpisodes:
    def test_merge_two_episodes(self, sample_dataset_dir):
        paths = sorted([
            os.path.join(sample_dataset_dir, f)
            for f in os.listdir(sample_dataset_dir)
            if f.endswith(".hdf5")
        ])[:2]
        output_path = os.path.join(sample_dataset_dir, "merged.hdf5")
        merge_episodes(paths, output_path)
        assert os.path.isfile(output_path)
        with h5py.File(output_path, "r") as f:
            assert f["/observations/qpos"].shape[0] == 10  # 5 + 5
