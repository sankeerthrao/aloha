# Contributing to ALOHA

Thank you for your interest in contributing to ALOHA! This guide will help you
get started.

## Development Setup

```bash
# Clone the repository
git clone https://github.com/Physical-Intelligence/aloha.git
cd aloha

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate

# Install in development mode with all extras
pip install -e ".[dev]"

# Verify installation
aloha version
pytest tests/ -v
```

## Project Structure

```
aloha/
  aloha_scripts/           # Main Python package
    __init__.py
    cli.py                 # CLI entry point (click-based)
    constants.py           # Legacy constants (preserved for compatibility)
    core/                  # Core modules
      __init__.py
      config.py            # Configuration system
      safety.py            # Safety controller
      data_pipeline.py     # HDF5 data reading/writing
      diagnostics.py       # Performance monitoring
      episode_manager.py   # Episode management
    utils/                 # Utility modules
      __init__.py
      logging.py           # Structured logging
      math_utils.py        # Trajectory and signal processing
      visualization.py     # Plotting and video generation
    # Legacy scripts (preserved)
    real_env.py
    robot_utils.py
    record_episodes.py
    one_side_teleop.py
    ...
  tests/                   # Test suite
  config/                  # Robot YAML configs
  launch/                  # ROS launch files
  msg/                     # ROS message definitions
  aloha2/                  # Hardware STL files
  .github/workflows/       # CI/CD
```

## Code Standards

- **Python 3.8+** compatibility required
- **Type hints** on all public function signatures
- **Docstrings** on all public classes and functions (NumPy style)
- **Formatting**: `ruff format`
- **Linting**: `ruff check`
- **Type checking**: `mypy aloha_scripts/ --ignore-missing-imports`

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --cov=aloha_scripts --cov-report=html

# Run a specific test file
pytest tests/test_config.py -v

# Run a specific test
pytest tests/test_config.py::test_default_config_values -v
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make your changes with tests
4. Ensure all checks pass: `ruff check . && mypy aloha_scripts/ && pytest tests/`
5. Commit with clear messages
6. Open a PR against `main`

## Architecture Decisions

### Configuration System
All configuration is centralized in `aloha_scripts/core/config.py` using
dataclasses. The old `constants.py` is preserved for backward compatibility but
new code should use the config system:

```python
from aloha_scripts.core.config import get_config
config = get_config()
dt = config.dt
```

### Safety System
The safety controller in `aloha_scripts/core/safety.py` provides:
- Joint limit enforcement
- Velocity limiting
- Tracking error detection
- E-stop management

All robot commands should pass through the safety controller.

### No ROS in Core
Core modules (`config`, `safety`, `data_pipeline`, `diagnostics`) must not
import ROS packages. This keeps them testable and usable in offline/simulation
contexts. ROS-specific code lives in the legacy scripts and launch files.
