"""
Centralized configuration system for ALOHA.

Provides validated, environment-aware configuration with YAML override support.
Replaces the scattered constants throughout the codebase with a single source of truth.
"""

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


# ---------------------------------------------------------------------------
# Data-classes for typed configuration
# ---------------------------------------------------------------------------

@dataclass
class GripperLimits:
    """Physical limits for a single gripper (position and joint space)."""
    position_open: float = 0.0
    position_close: float = 0.0
    joint_open: float = 0.0
    joint_close: float = 0.0

    # Derived helpers ---------------------------------------------------
    def normalize_position(self, x: float) -> float:
        """Map raw position to [0, 1]."""
        span = self.position_open - self.position_close
        if abs(span) < 1e-12:
            return 0.0
        return (x - self.position_close) / span

    def unnormalize_position(self, x: float) -> float:
        """Map [0, 1] back to raw position."""
        return x * (self.position_open - self.position_close) + self.position_close

    def normalize_joint(self, x: float) -> float:
        span = self.joint_open - self.joint_close
        if abs(span) < 1e-12:
            return 0.0
        return (x - self.joint_close) / span

    def unnormalize_joint(self, x: float) -> float:
        return x * (self.joint_open - self.joint_close) + self.joint_close

    def normalize_velocity(self, x: float) -> float:
        span = self.position_open - self.position_close
        if abs(span) < 1e-12:
            return 0.0
        return x / span

    def pos_to_joint(self, x: float) -> float:
        """Convert position-space value to joint-space."""
        return self.normalize_position(x) * (self.joint_open - self.joint_close) + self.joint_close

    def joint_to_pos(self, x: float) -> float:
        """Convert joint-space value to position-space."""
        return self.unnormalize_position(
            (x - self.joint_close) / (self.joint_open - self.joint_close)
            if abs(self.joint_open - self.joint_close) > 1e-12
            else 0.0
        )

    @property
    def joint_mid(self) -> float:
        return (self.joint_open + self.joint_close) / 2.0


@dataclass
class SafetyLimits:
    """Safety constraints for robot operation."""
    max_joint_velocity: float = 10.0         # rad/s (permissive for 1kHz control loop)
    max_joint_acceleration: float = 50.0     # rad/s^2 (permissive for 1kHz control loop)
    max_gripper_force: float = 10.0          # N
    joint_position_margin: float = 0.05      # rad from hard stops
    emergency_deceleration: float = 20.0     # rad/s^2
    watchdog_timeout: float = 0.5            # seconds
    max_position_error: float = 0.5          # rad -- triggers e-stop if exceeded
    current_limit_gripper: int = 200         # mA

    # Per-joint limits (6 joints, in rad)
    joint_lower_limits: Tuple[float, ...] = (-3.14, -1.88, -1.65, -3.14, -1.75, -3.14)
    joint_upper_limits: Tuple[float, ...] = (3.14, 1.99, 1.61, 3.14, 2.15, 3.14)


@dataclass
class CameraConfig:
    """Configuration for a single camera."""
    name: str = ""
    width: int = 640
    height: int = 480
    fps: int = 30
    encoding: str = "bgr8"


@dataclass
class TaskConfig:
    """Configuration for a single task (dataset collection)."""
    dataset_dir: str = ""
    num_episodes: int = 50
    episode_len: int = 1000
    camera_names: List[str] = field(default_factory=lambda: [
        "cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"
    ])


@dataclass
class PerformanceConfig:
    """Performance tuning parameters."""
    control_dt: float = 0.001                # seconds -- main control loop period
    image_buffer_size: int = 50              # frames
    hdf5_chunk_size: int = 1                 # timesteps per chunk
    hdf5_cache_bytes: int = 2 * 1024 * 1024  # 2 MiB rdcc
    min_acceptable_freq: float = 42.0        # Hz
    compression: Optional[str] = None        # None | "gzip" | "lzf"
    compression_level: int = 4               # 1-9 for gzip


@dataclass
class AlohaConfig:
    """Top-level ALOHA configuration."""

    # --- Physical constants ---
    dt: float = 0.001
    joint_names: List[str] = field(default_factory=lambda: [
        "waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"
    ])
    start_arm_pose: List[float] = field(default_factory=lambda: [
        0, -0.96, 1.16, 0, -0.3, 0, 0.02239, -0.02239,
        0, -0.96, 1.16, 0, -0.3, 0, 0.02239, -0.02239,
    ])

    # --- Gripper limits ---
    master_gripper: GripperLimits = field(default_factory=lambda: GripperLimits(
        position_open=0.02417, position_close=0.01244,
        joint_open=0.3083, joint_close=-0.6842,
    ))
    puppet_gripper: GripperLimits = field(default_factory=lambda: GripperLimits(
        position_open=0.05800, position_close=0.01844,
        joint_open=1.4910, joint_close=-0.6213,
    ))

    # --- Safety ---
    safety: SafetyLimits = field(default_factory=SafetyLimits)

    # --- Cameras ---
    cameras: List[CameraConfig] = field(default_factory=lambda: [
        CameraConfig(name="cam_high", width=640, height=480, fps=30),
        CameraConfig(name="cam_low", width=640, height=480, fps=30),
        CameraConfig(name="cam_left_wrist", width=640, height=480, fps=30),
        CameraConfig(name="cam_right_wrist", width=640, height=480, fps=30),
    ])

    # --- Tasks ---
    data_dir: str = ""
    tasks: Dict[str, TaskConfig] = field(default_factory=dict)

    # --- Performance ---
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)

    # --- Robot models ---
    master_model: str = "wx250s"
    puppet_model: str = "vx300s"

    # ------------------------------------------------------------------
    # Derived helpers that mirror the old lambda constants
    # ------------------------------------------------------------------

    def master2puppet_position(self, x: float) -> float:
        """Convert master gripper position to puppet gripper position."""
        normalized = self.master_gripper.normalize_position(x)
        return self.puppet_gripper.unnormalize_position(normalized)

    def master2puppet_joint(self, x: float) -> float:
        """Convert master gripper joint to puppet gripper joint."""
        normalized = self.master_gripper.normalize_joint(x)
        return self.puppet_gripper.unnormalize_joint(normalized)

    @property
    def camera_names(self) -> List[str]:
        return [c.name for c in self.cameras]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Config loading / saving
# ---------------------------------------------------------------------------

_DEFAULT_CONFIG_PATHS = [
    Path("aloha_config.yaml"),
    Path.home() / ".config" / "aloha" / "config.yaml",
    Path("/etc/aloha/config.yaml"),
]


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into *base* (mutates *base*)."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _apply_dict_to_dataclass(dc: Any, d: dict) -> None:
    """Recursively apply dict values to a dataclass instance."""
    for key, value in d.items():
        if not hasattr(dc, key):
            continue
        current = getattr(dc, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _apply_dict_to_dataclass(current, value)
        elif isinstance(current, list) and isinstance(value, list):
            # For lists of dataclasses (e.g. cameras), try to reconstruct
            if len(value) > 0 and isinstance(value[0], dict):
                field_type = type(current[0]) if current else None
                if field_type and hasattr(field_type, "__dataclass_fields__"):
                    setattr(dc, key, [field_type(**item) for item in value])
                else:
                    setattr(dc, key, value)
            else:
                setattr(dc, key, value)
        elif isinstance(current, tuple) and isinstance(value, (list, tuple)):
            setattr(dc, key, tuple(value))
        else:
            if current is not None and not isinstance(value, type(current)):
                try:
                    value = type(current)(value)
                except (ValueError, TypeError):
                    pass  # Keep the raw value if coercion fails
            setattr(dc, key, value)


def load_config(path: Optional[str] = None) -> AlohaConfig:
    """
    Load ALOHA configuration.

    Resolution order (later overrides earlier):
        1. Built-in defaults (this dataclass)
        2. Config file (explicit *path* or auto-discovered)
        3. Environment variables prefixed with ``ALOHA_``

    Parameters
    ----------
    path : str, optional
        Explicit path to a YAML config file.

    Returns
    -------
    AlohaConfig
    """
    config = AlohaConfig()

    # --- YAML config ---
    config_path = None
    if path:
        config_path = Path(path)
    else:
        env_path = os.environ.get("ALOHA_CONFIG")
        if env_path:
            config_path = Path(env_path)
        else:
            for candidate in _DEFAULT_CONFIG_PATHS:
                if candidate.is_file():
                    config_path = candidate
                    break

    if config_path and config_path.is_file():
        with open(config_path) as f:
            yaml_data = yaml.safe_load(f) or {}
        _apply_dict_to_dataclass(config, yaml_data)

    # --- Environment overrides ---
    env_dt = os.environ.get("ALOHA_DT")
    if env_dt:
        config.dt = float(env_dt)
    env_data_dir = os.environ.get("ALOHA_DATA_DIR")
    if env_data_dir:
        config.data_dir = env_data_dir

    return config


def _tuples_to_lists(obj: Any) -> Any:
    """Recursively convert tuples to lists for YAML-safe serialization."""
    if isinstance(obj, dict):
        return {k: _tuples_to_lists(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_tuples_to_lists(item) for item in obj]
    return obj


def save_config(config: AlohaConfig, path: str) -> None:
    """Save configuration to a YAML file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data = _tuples_to_lists(config.to_dict())
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


# ---------------------------------------------------------------------------
# Module-level singleton (lazy)
# ---------------------------------------------------------------------------

_GLOBAL_CONFIG: Optional[AlohaConfig] = None


def get_config() -> AlohaConfig:
    """Return the global configuration singleton (lazy-loaded)."""
    global _GLOBAL_CONFIG
    if _GLOBAL_CONFIG is None:
        _GLOBAL_CONFIG = load_config()
    return _GLOBAL_CONFIG


def set_config(config: AlohaConfig) -> None:
    """Override the global configuration singleton."""
    global _GLOBAL_CONFIG
    _GLOBAL_CONFIG = config
