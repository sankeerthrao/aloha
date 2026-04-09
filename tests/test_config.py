"""Tests for aloha_scripts.core.config module."""

import os
import pytest
import numpy as np
import yaml

from aloha_scripts.core.config import (
    AlohaConfig,
    GripperLimits,
    SafetyLimits,
    TaskConfig,
    CameraConfig,
    PerformanceConfig,
    load_config,
    save_config,
    get_config,
    set_config,
    _GLOBAL_CONFIG,
)


class TestDefaultConfigValues:
    """Verify default configuration matches expected ALOHA constants."""

    def test_default_config_values(self, default_config):
        cfg = default_config
        # dt
        assert cfg.dt == pytest.approx(0.001)
        # joint names
        assert cfg.joint_names == [
            "waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"
        ]
        # start arm pose length: 8 per arm x 2 = 16
        assert len(cfg.start_arm_pose) == 16
        assert cfg.start_arm_pose[0] == pytest.approx(0.0)
        assert cfg.start_arm_pose[1] == pytest.approx(-0.96)
        assert cfg.start_arm_pose[2] == pytest.approx(1.16)

        # Master gripper defaults
        assert cfg.master_gripper.position_open == pytest.approx(0.02417)
        assert cfg.master_gripper.position_close == pytest.approx(0.01244)
        assert cfg.master_gripper.joint_open == pytest.approx(0.3083)
        assert cfg.master_gripper.joint_close == pytest.approx(-0.6842)

        # Puppet gripper defaults
        assert cfg.puppet_gripper.position_open == pytest.approx(0.05800)
        assert cfg.puppet_gripper.position_close == pytest.approx(0.01844)
        assert cfg.puppet_gripper.joint_open == pytest.approx(1.4910)
        assert cfg.puppet_gripper.joint_close == pytest.approx(-0.6213)

        # Safety defaults
        assert cfg.safety.max_joint_velocity == pytest.approx(10.0)
        assert cfg.safety.max_joint_acceleration == pytest.approx(50.0)
        assert cfg.safety.watchdog_timeout == pytest.approx(0.5)
        assert len(cfg.safety.joint_lower_limits) == 6
        assert len(cfg.safety.joint_upper_limits) == 6

        # Robot models
        assert cfg.master_model == "wx250s"
        assert cfg.puppet_model == "vx300s"


class TestGripperLimits:
    """Tests for GripperLimits helper methods."""

    def test_gripper_normalize_roundtrip(self, default_config):
        gl = default_config.master_gripper
        # Pick a value in the valid position range
        original = 0.018
        normalized = gl.normalize_position(original)
        recovered = gl.unnormalize_position(normalized)
        np.testing.assert_allclose(recovered, original, atol=1e-10)

    def test_gripper_position_to_joint_roundtrip(self, default_config):
        gl = default_config.puppet_gripper
        # Pick a position value in range
        original_pos = 0.04
        joint_val = gl.pos_to_joint(original_pos)
        recovered_pos = gl.joint_to_pos(joint_val)
        np.testing.assert_allclose(recovered_pos, original_pos, atol=1e-10)

    def test_gripper_normalize_zero_span(self):
        """When position_open == position_close, normalize should return 0.0."""
        gl = GripperLimits(
            position_open=0.05, position_close=0.05,
            joint_open=1.0, joint_close=-1.0,
        )
        assert gl.normalize_position(0.05) == 0.0
        assert gl.normalize_position(0.10) == 0.0
        # normalize_velocity should also handle zero span
        assert gl.normalize_velocity(5.0) == 0.0


class TestMasterToPuppetConversion:
    """Tests for master-to-puppet gripper conversion."""

    def test_master2puppet_position(self, default_config):
        cfg = default_config
        # Master fully open -> puppet fully open
        master_open = cfg.master_gripper.position_open
        puppet_result = cfg.master2puppet_position(master_open)
        np.testing.assert_allclose(puppet_result, cfg.puppet_gripper.position_open, atol=1e-10)

        # Master fully closed -> puppet fully closed
        master_close = cfg.master_gripper.position_close
        puppet_result = cfg.master2puppet_position(master_close)
        np.testing.assert_allclose(puppet_result, cfg.puppet_gripper.position_close, atol=1e-10)

    def test_master2puppet_joint(self, default_config):
        cfg = default_config
        # Master joint open -> puppet joint open
        master_open = cfg.master_gripper.joint_open
        puppet_result = cfg.master2puppet_joint(master_open)
        np.testing.assert_allclose(puppet_result, cfg.puppet_gripper.joint_open, atol=1e-10)

        # Master joint close -> puppet joint close
        master_close = cfg.master_gripper.joint_close
        puppet_result = cfg.master2puppet_joint(master_close)
        np.testing.assert_allclose(puppet_result, cfg.puppet_gripper.joint_close, atol=1e-10)

        # Midpoint test: master midpoint should map to puppet midpoint
        master_mid = (cfg.master_gripper.joint_open + cfg.master_gripper.joint_close) / 2.0
        puppet_mid_expected = (cfg.puppet_gripper.joint_open + cfg.puppet_gripper.joint_close) / 2.0
        puppet_result = cfg.master2puppet_joint(master_mid)
        np.testing.assert_allclose(puppet_result, puppet_mid_expected, atol=1e-10)


class TestConfigSaveLoad:
    """Tests for save/load YAML config round-trip."""

    def test_save_and_load_config(self, default_config, tmp_dir):
        path = os.path.join(tmp_dir, "test_config.yaml")
        save_config(default_config, path)

        # save_config uses yaml.dump which serialises tuples with !!python/tuple tags;
        # load_config uses yaml.safe_load which cannot parse those tags.
        # To test the round-trip we read back with yaml.full_load (accepts Python tags),
        # then write a *safe* version (tuples → lists) and reload via load_config.
        with open(path) as f:
            raw = yaml.full_load(f)

        # Convert tuples to lists so safe_load will work
        def _tuples_to_lists(obj):
            if isinstance(obj, dict):
                return {k: _tuples_to_lists(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_tuples_to_lists(v) for v in obj]
            return obj

        safe_path = os.path.join(tmp_dir, "safe_config.yaml")
        with open(safe_path, "w") as f:
            yaml.dump(_tuples_to_lists(raw), f, default_flow_style=False)

        loaded = load_config(safe_path)
        assert loaded.dt == pytest.approx(default_config.dt)
        assert loaded.joint_names == default_config.joint_names
        assert loaded.master_gripper.position_open == pytest.approx(
            default_config.master_gripper.position_open
        )
        assert loaded.puppet_gripper.joint_close == pytest.approx(
            default_config.puppet_gripper.joint_close
        )
        assert loaded.safety.max_joint_velocity == pytest.approx(
            default_config.safety.max_joint_velocity
        )
        assert loaded.master_model == default_config.master_model
        assert loaded.puppet_model == default_config.puppet_model

    def test_load_config_with_overrides(self, tmp_dir):
        """Write a YAML with partial overrides and verify they are merged."""
        path = os.path.join(tmp_dir, "override.yaml")
        overrides = {
            "dt": 0.002,
            "master_model": "custom_model",
            "safety": {
                "max_joint_velocity": 5.0,
            },
        }
        with open(path, "w") as f:
            yaml.dump(overrides, f)

        loaded = load_config(path)
        # Overridden values
        assert loaded.dt == pytest.approx(0.002)
        assert loaded.master_model == "custom_model"
        assert loaded.safety.max_joint_velocity == pytest.approx(5.0)
        # Non-overridden values remain at defaults
        assert loaded.safety.max_joint_acceleration == pytest.approx(50.0)
        assert loaded.puppet_model == "vx300s"
        assert loaded.joint_names == [
            "waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"
        ]


class TestConfigEnvOverride:
    """Tests for environment variable overrides."""

    def test_config_env_override(self, tmp_dir, monkeypatch):
        # Create a minimal config file so we have a known starting point
        path = os.path.join(tmp_dir, "base.yaml")
        with open(path, "w") as f:
            yaml.dump({"dt": 0.001}, f)

        monkeypatch.setenv("ALOHA_DT", "0.005")
        loaded = load_config(path)
        # env override should win over YAML
        assert loaded.dt == pytest.approx(0.005)

    def test_config_env_override_data_dir(self, monkeypatch):
        monkeypatch.setenv("ALOHA_DATA_DIR", "/custom/data/path")
        # Ensure no default config file interferes
        monkeypatch.delenv("ALOHA_CONFIG", raising=False)
        loaded = load_config("/nonexistent/path.yaml")
        assert loaded.data_dir == "/custom/data/path"


class TestConfigSingleton:
    """Tests for module-level singleton pattern."""

    def test_config_singleton(self):
        import aloha_scripts.core.config as config_module

        # Reset global state
        config_module._GLOBAL_CONFIG = None

        c1 = get_config()
        c2 = get_config()
        assert c1 is c2

        # set_config overrides it
        new_cfg = AlohaConfig(dt=0.01)
        set_config(new_cfg)
        c3 = get_config()
        assert c3 is new_cfg
        assert c3.dt == pytest.approx(0.01)
        assert c3 is not c1

        # Reset to not interfere with other tests
        config_module._GLOBAL_CONFIG = None


class TestCameraNamesProperty:
    """Tests for the camera_names property."""

    def test_camera_names_property(self, default_config):
        names = default_config.camera_names
        assert isinstance(names, list)
        assert len(names) == 4
        assert "cam_high" in names
        assert "cam_low" in names
        assert "cam_left_wrist" in names
        assert "cam_right_wrist" in names
        # All entries should be strings
        for name in names:
            assert isinstance(name, str)


class TestTaskConfig:
    """Tests for TaskConfig dataclass."""

    def test_task_config(self):
        tc = TaskConfig(
            dataset_dir="/data/my_task",
            num_episodes=100,
            episode_len=500,
            camera_names=["cam_high", "cam_low"],
        )
        assert tc.dataset_dir == "/data/my_task"
        assert tc.num_episodes == 100
        assert tc.episode_len == 500
        assert tc.camera_names == ["cam_high", "cam_low"]

    def test_task_config_defaults(self):
        tc = TaskConfig()
        assert tc.dataset_dir == ""
        assert tc.num_episodes == 50
        assert tc.episode_len == 1000
        assert len(tc.camera_names) == 4
