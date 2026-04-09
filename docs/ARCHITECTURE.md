# ALOHA Architecture

## System Overview

```
                    +-----------------+
                    |   Operator UI   |
                    |  (CLI / ROS)    |
                    +--------+--------+
                             |
                    +--------v--------+
                    |   Safety Layer  |
                    | (core/safety)   |
                    +--------+--------+
                             |
              +--------------+--------------+
              |                             |
    +---------v---------+         +---------v---------+
    |   Master Arms     |         |   Puppet Arms     |
    | (wx250s x 2)      |         | (vx300s x 2)      |
    +-------------------+         +-------------------+
                                          |
                              +-----------+-----------+
                              |                       |
                    +---------v---------+   +---------v---------+
                    |   Camera System   |   |   Data Pipeline   |
                    | (RealSense x 4)   |   | (core/data_pipe)  |
                    +-------------------+   +-------------------+
                                                      |
                                            +---------v---------+
                                            |   HDF5 Episodes   |
                                            +-------------------+
```

## Module Dependency Graph

```
cli.py
  -> core/config.py        (configuration)
  -> core/data_pipeline.py (dataset operations)
  -> core/diagnostics.py   (health checks)
  -> core/episode_manager.py (episode management)

real_env.py
  -> core/config.py        (constants)
  -> core/safety.py        (action validation)
  -> robot_utils.py        (low-level robot control)

record_episodes.py
  -> real_env.py
  -> core/data_pipeline.py (episode writing)
  -> core/diagnostics.py   (performance monitoring)

utils/math_utils.py        (standalone, no deps)
utils/visualization.py     (standalone, matplotlib + cv2)
utils/logging.py           (standalone, stdlib only)

core/config.py             (standalone, yaml only)
core/safety.py             -> core/config.py
core/data_pipeline.py      (standalone, h5py + numpy)
core/diagnostics.py        (standalone, numpy only)
core/episode_manager.py    (standalone, h5py + numpy)
```

## Design Principles

### 1. No ROS in Core
All modules under `aloha_scripts/core/` and `aloha_scripts/utils/` are
ROS-free. They can be imported and tested on any machine without a ROS
installation. ROS-specific code lives only in the legacy scripts
(`real_env.py`, `robot_utils.py`, etc.) and launch files.

### 2. Configuration over Constants
Instead of scattered magic numbers, all tunable parameters live in
`core/config.py` as typed dataclasses. Configuration can be loaded from
YAML files, environment variables, or programmatic overrides.

### 3. Safety First
Every command to the robot should pass through `core/safety.py`. The safety
controller enforces joint limits, velocity limits, and tracks error to
prevent dangerous motions. It includes a watchdog timer and e-stop capability.

### 4. Data Pipeline Separation
Episode data I/O is cleanly separated from robot control. The
`data_pipeline.py` module handles HDF5 reading, writing, compression, and
validation without any dependency on real-time robot state.

### 5. Observable System
The diagnostics module provides latency tracking, performance profiling,
and system health checks. These are non-intrusive and can be enabled/disabled
without affecting core functionality.

## Data Flow: Episode Recording

```
1. opening_ceremony()
   - Move all robots to start position
   - Wait for operator gripper press

2. for each timestep:
   a. get_action() -> read master arm joint positions
   b. env.step(action) -> send to puppet arms, collect observations
   c. Append (observation, action) to buffer
   d. PerformanceProfiler.tick()

3. Post-collection:
   a. Check frequency > 42 Hz (quality gate)
   b. Write HDF5 with EpisodeWriter
   c. Optional: validate with validate_episode()
```

## Data Flow: Teleoperation

```
1. prep_robots()
   - Configure motor operating modes
   - Move to start position

2. press_to_start()
   - Wait for operator gripper close

3. while True:
   a. Read master arm joint states
   b. SafetyController.check_and_limit()
   c. Send to puppet arm
   d. sleep(DT)
```

## Key Constants

| Parameter | Value | Description |
|-----------|-------|-------------|
| DT | 0.001 s | Control loop period (1 kHz) |
| Master model | wx250s | WidowX-250 6DOF |
| Puppet model | vx300s | ViperX-300 6DOF |
| Image size | 640x480 | Camera resolution |
| Action dim | 14 | 6 joints + 1 gripper per arm x 2 |
| Min frequency | 42 Hz | Quality threshold for recordings |
