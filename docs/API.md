# ALOHA API Reference

## CLI Commands

The `aloha` CLI provides a unified entry point for all operations.

### System Information

```bash
# Show version
aloha version

# Show system info (Python version, config location, etc.)
aloha info

# Run system health checks
aloha health
```

### Configuration

```bash
# Show current configuration
aloha config show

# Generate a default config file
aloha config init
aloha config init --output /path/to/config.yaml
```

### Dataset Management

```bash
# Show dataset statistics
aloha dataset info /path/to/dataset/

# Validate all episodes in a dataset
aloha dataset validate /path/to/dataset/

# Re-compress a dataset (smaller file sizes)
aloha dataset compress /path/to/src/ /path/to/dst/ --compression gzip --level 4
```

---

## Python API

### Configuration

```python
from aloha_scripts.core.config import (
    AlohaConfig,
    load_config,
    save_config,
    get_config,
    set_config,
)

# Load from default locations
config = load_config()

# Load from specific file
config = load_config("/path/to/config.yaml")

# Access typed fields
print(config.dt)                          # 0.001
print(config.master_model)                # "wx250s"
print(config.camera_names)                # ["cam_high", ...]
print(config.safety.max_joint_velocity)   # 10.0

# Gripper conversion helpers
puppet_pos = config.master2puppet_position(master_pos)
puppet_joint = config.master2puppet_joint(master_joint)

# Gripper normalization
normalized = config.master_gripper.normalize_position(raw_pos)  # -> [0, 1]
raw = config.master_gripper.unnormalize_position(normalized)    # -> raw

# Save configuration
save_config(config, "my_config.yaml")
```

### Safety Controller

```python
from aloha_scripts.core.safety import SafetyController, validate_action

# Create controller (uses global config by default)
safety = SafetyController()

# In control loop:
safe_positions = safety.check_and_limit(
    target_positions=target,    # desired joint positions
    current_positions=current,  # current joint positions
    dt=0.001,                   # timestep
)

# Check e-stop state
if safety.is_estopped:
    print(f"E-STOP: {safety.state.estop_reason}")
    # After resolving issue:
    safety.reset_estop()

# Manual e-stop
safety.trigger_estop("Operator pressed stop")

# Stateless action validation
is_valid, issues = validate_action(action_array)
if not is_valid:
    for issue in issues:
        print(f"  - {issue}")
```

### Data Pipeline

```python
from aloha_scripts.core.data_pipeline import (
    EpisodeWriter,
    EpisodeDataset,
    DatasetStatistics,
    validate_episode,
)

# Write an episode
with EpisodeWriter("episode_0.hdf5", max_timesteps=1000,
                   camera_names=["cam_high", "cam_low"]) as writer:
    for t in range(1000):
        writer.add_timestep(qpos, qvel, effort, action, images)
    writer.finalize()

# Read an episode
with EpisodeDataset("episode_0.hdf5") as ds:
    print(ds.get_metadata())
    for i in range(len(ds)):
        step = ds.get_timestep(i)
        print(step["qpos"].shape)  # (14,)

# Validate
is_valid, issues = validate_episode("episode_0.hdf5")

# Dataset statistics
stats = DatasetStatistics.from_directory("/data/aloha/task/")
print(stats.summary())
```

### Diagnostics

```python
from aloha_scripts.core.diagnostics import (
    PerformanceProfiler,
    SystemHealthCheck,
    EpisodeQualityMetrics,
)

# Performance profiling
profiler = PerformanceProfiler()
for t in range(1000):
    with profiler.phase("get_action"):
        action = get_action()
    with profiler.phase("step_env"):
        env.step(action)
    profiler.tick()

print(profiler.report())
print(f"Healthy: {profiler.is_healthy()}")

# System health
health = SystemHealthCheck()
for name, passed, msg in health.run_all_checks():
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}: {msg}")

# Episode quality
metrics = EpisodeQualityMetrics(dt_history)
print(f"Frequency: {metrics.frequency_mean:.1f} +/- {metrics.frequency_std:.1f} Hz")
print(f"Jitter: {metrics.jitter_ms:.2f} ms")
print(f"Dropped frames: {metrics.dropped_frames()}")
```

### Math Utilities

```python
from aloha_scripts.utils.math_utils import (
    linear_interpolation,
    cubic_interpolation,
    trapezoidal_velocity_profile,
    moving_average,
    compute_joint_velocities,
    wrap_angle,
    is_pose_near,
)

# Smooth trajectory generation
traj = cubic_interpolation(start_pose, end_pose, num_steps=1000)

# Trapezoidal velocity profile (acceleration-limited)
traj = trapezoidal_velocity_profile(start, end, max_vel=2.0, max_acc=5.0, dt=0.001)

# Signal smoothing
smoothed = moving_average(noisy_data, window=5)

# Velocity computation
velocities = compute_joint_velocities(positions, dt=0.001)
```

### Logging

```python
from aloha_scripts.utils.logging import setup_logging, get_logger, LogContext

# Setup (call once at startup)
setup_logging(level="DEBUG", log_dir="/var/log/aloha")

# Get a logger
logger = get_logger("my_module")
logger.info("Starting teleoperation")

# Timed operations
with LogContext(logger, "episode_recording"):
    record_episode()
# Logs: "episode_recording started" / "episode_recording completed in 42.3s"
```
