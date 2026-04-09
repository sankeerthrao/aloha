"""
Diagnostics and performance monitoring for ALOHA robot teleoperation.

Provides real-time latency tracking, control-loop profiling, system health
checks, and episode quality assessment — all without ROS dependencies.

Usage::

    from aloha_scripts.core.diagnostics import (
        LatencyTracker,
        PerformanceProfiler,
        SystemHealthCheck,
        EpisodeQualityMetrics,
        format_diagnostics_report,
    )

    profiler = PerformanceProfiler()
    health = SystemHealthCheck()

    # In the control loop:
    profiler.tick()
    with profiler.phase("get_action"):
        action = policy(obs)
    with profiler.phase("step_env"):
        env.step(action)
    with profiler.phase("record_data"):
        recorder.write(obs, action)

    print(profiler.report())
    print(format_diagnostics_report(profiler, health))
"""

from __future__ import annotations

import os
import platform
import shutil
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime
from typing import (
    Dict,
    Generator,
    List,
    Optional,
    Tuple,
    Union,
)

import numpy as np


# ---------------------------------------------------------------------------
# LatencyTracker
# ---------------------------------------------------------------------------

class LatencyTracker:
    """Track timing of individual operations over a rolling window.

    Parameters
    ----------
    name : str
        Human-readable label for the tracked operation.
    window_size : int
        Number of most-recent measurements to retain for statistics.
    """

    def __init__(self, name: str, window_size: int = 1000) -> None:
        self.name = name
        self._window_size = window_size
        self._samples: deque[float] = deque(maxlen=window_size)
        self._start_time: Optional[float] = None
        self._count: int = 0

    # --- Manual start / stop -----------------------------------------------

    def start(self) -> None:
        """Mark the beginning of the timed span."""
        self._start_time = time.monotonic()

    def stop(self) -> float:
        """Mark the end of the timed span and record the duration.

        Returns
        -------
        float
            Elapsed time in **seconds**.

        Raises
        ------
        RuntimeError
            If ``start()`` was not called first.
        """
        if self._start_time is None:
            raise RuntimeError(
                f"LatencyTracker '{self.name}': stop() called without start()"
            )
        elapsed = time.monotonic() - self._start_time
        self._start_time = None
        self._record(elapsed)
        return elapsed

    # --- Context-manager interface -----------------------------------------

    @contextmanager
    def measure(self) -> Generator[None, None, None]:
        """Context manager that times the enclosed block.

        Example::

            with tracker.measure():
                do_work()
        """
        self.start()
        try:
            yield
        finally:
            self.stop()

    # --- Statistics (all in milliseconds) ----------------------------------

    @property
    def count(self) -> int:
        """Total number of recorded samples (including those evicted)."""
        return self._count

    @property
    def mean_ms(self) -> float:
        """Mean latency in milliseconds over the current window."""
        if not self._samples:
            return 0.0
        return float(np.mean(self._as_ms()))

    @property
    def std_ms(self) -> float:
        """Standard deviation of latency in milliseconds."""
        if len(self._samples) < 2:
            return 0.0
        return float(np.std(self._as_ms(), ddof=1))

    @property
    def p50_ms(self) -> float:
        """Median (50th percentile) latency in milliseconds."""
        if not self._samples:
            return 0.0
        return float(np.percentile(self._as_ms(), 50))

    @property
    def p95_ms(self) -> float:
        """95th percentile latency in milliseconds."""
        if not self._samples:
            return 0.0
        return float(np.percentile(self._as_ms(), 95))

    @property
    def p99_ms(self) -> float:
        """99th percentile latency in milliseconds."""
        if not self._samples:
            return 0.0
        return float(np.percentile(self._as_ms(), 99))

    @property
    def max_ms(self) -> float:
        """Maximum observed latency in milliseconds (within the window)."""
        if not self._samples:
            return 0.0
        return float(max(self._samples)) * 1000.0

    @property
    def min_ms(self) -> float:
        """Minimum observed latency in milliseconds (within the window)."""
        if not self._samples:
            return 0.0
        return float(min(self._samples)) * 1000.0

    # --- Utilities ---------------------------------------------------------

    def reset(self) -> None:
        """Discard all recorded samples and reset the counter."""
        self._samples.clear()
        self._count = 0
        self._start_time = None

    def summary(self) -> str:
        """Return a formatted one-line summary of latency statistics."""
        if not self._samples:
            return f"{self.name}: no samples"
        return (
            f"{self.name}: "
            f"mean={self.mean_ms:.2f}ms  "
            f"std={self.std_ms:.2f}ms  "
            f"p50={self.p50_ms:.2f}ms  "
            f"p95={self.p95_ms:.2f}ms  "
            f"p99={self.p99_ms:.2f}ms  "
            f"min={self.min_ms:.2f}ms  "
            f"max={self.max_ms:.2f}ms  "
            f"n={self._count}"
        )

    # --- Private helpers ---------------------------------------------------

    def _record(self, elapsed_s: float) -> None:
        self._samples.append(elapsed_s)
        self._count += 1

    def _as_ms(self) -> np.ndarray:
        return np.array(self._samples, dtype=np.float64) * 1000.0


# ---------------------------------------------------------------------------
# PerformanceProfiler
# ---------------------------------------------------------------------------

class PerformanceProfiler:
    """Profile the ALOHA control loop.

    Tracks named phases (e.g. ``get_action``, ``step_env``, ``record_data``,
    ``total``) and computes per-phase latency statistics as well as overall
    loop frequency.

    Parameters
    ----------
    window_size : int
        Rolling window size forwarded to each internal ``LatencyTracker``.
    """

    _DEFAULT_PHASES = ("get_action", "step_env", "record_data", "total")

    def __init__(self, window_size: int = 1000) -> None:
        self._window_size = window_size
        self._trackers: Dict[str, LatencyTracker] = {}
        for name in self._DEFAULT_PHASES:
            self._trackers[name] = LatencyTracker(name, window_size)

        # For frequency estimation
        self._tick_times: deque[float] = deque(maxlen=window_size)

    # --- Phase timing ------------------------------------------------------

    @contextmanager
    def phase(self, name: str) -> Generator[None, None, None]:
        """Context manager to time a named phase.

        Creates the tracker on first use.

        Parameters
        ----------
        name : str
            Phase name (e.g. ``"get_action"``).
        """
        tracker = self._get_or_create(name)
        with tracker.measure():
            yield

    # --- Loop frequency ----------------------------------------------------

    def tick(self) -> None:
        """Mark a loop-iteration boundary.

        Call this once at the start (or end) of every control loop iteration
        to enable frequency estimation.
        """
        self._tick_times.append(time.monotonic())

    def get_frequency(self) -> float:
        """Estimate the current loop frequency in Hz.

        Uses the intervals between the last *N* ``tick()`` calls.

        Returns
        -------
        float
            Frequency in Hz, or ``0.0`` if fewer than two ticks recorded.
        """
        if len(self._tick_times) < 2:
            return 0.0
        times = np.array(self._tick_times, dtype=np.float64)
        intervals = np.diff(times)
        mean_dt = float(np.mean(intervals))
        if mean_dt <= 0:
            return 0.0
        return 1.0 / mean_dt

    # --- Health check ------------------------------------------------------

    def is_healthy(self, min_freq: float = 42.0) -> bool:
        """Return ``True`` if the loop frequency meets the minimum threshold.

        Parameters
        ----------
        min_freq : float
            Minimum acceptable loop frequency in Hz.
        """
        freq = self.get_frequency()
        if freq == 0.0:
            # Not enough data yet — assume healthy.
            return True
        return freq >= min_freq

    # --- Reporting ---------------------------------------------------------

    def report(self) -> str:
        """Return a multi-line performance report for all tracked phases."""
        lines: List[str] = []
        lines.append("┌─────────────────────────────────────────────────────────────┐")
        lines.append("│               Performance Profiler Report                   │")
        lines.append("├─────────────────────────────────────────────────────────────┤")

        freq = self.get_frequency()
        healthy = self.is_healthy()
        status = "✓ HEALTHY" if healthy else "✗ DEGRADED"
        lines.append(f"│  Loop frequency: {freq:8.1f} Hz   Status: {status:<14s}    │")
        lines.append("├─────────────────────────────────────────────────────────────┤")

        header = (
            f"│  {'Phase':<16s} {'mean':>7s} {'p50':>7s} {'p95':>7s} "
            f"{'p99':>7s} {'max':>7s}  │"
        )
        lines.append(header)
        lines.append("│  " + "─" * 55 + "  │")

        for name in list(self._trackers.keys()):
            t = self._trackers[name]
            if t.count == 0:
                continue
            row = (
                f"│  {name:<16s} "
                f"{t.mean_ms:6.2f}ms "
                f"{t.p50_ms:6.2f}ms "
                f"{t.p95_ms:6.2f}ms "
                f"{t.p99_ms:6.2f}ms "
                f"{t.max_ms:6.2f}ms  │"
            )
            lines.append(row)

        lines.append("└─────────────────────────────────────────────────────────────┘")
        return "\n".join(lines)

    # --- Private helpers ---------------------------------------------------

    def _get_or_create(self, name: str) -> LatencyTracker:
        if name not in self._trackers:
            self._trackers[name] = LatencyTracker(name, self._window_size)
        return self._trackers[name]


# ---------------------------------------------------------------------------
# SystemHealthCheck
# ---------------------------------------------------------------------------

class SystemHealthCheck:
    """Check system readiness for ALOHA robot operation.

    Inspects USB device symlinks, available disk space, and system memory
    without importing any ROS packages.

    Parameters
    ----------
    usb_devices : list of str, optional
        Device paths expected to exist (default: DXL + CAM symlinks).
    """

    _DEFAULT_USB_DEVICES = [
        "/dev/ttyDXL_master_left",
        "/dev/ttyDXL_master_right",
        "/dev/ttyDXL_puppet_left",
        "/dev/ttyDXL_puppet_right",
        "/dev/CAM_high",
        "/dev/CAM_low",
        "/dev/CAM_left_wrist",
        "/dev/CAM_right_wrist",
    ]

    def __init__(
        self,
        usb_devices: Optional[List[str]] = None,
    ) -> None:
        self._usb_devices = usb_devices or list(self._DEFAULT_USB_DEVICES)

    # --- Individual checks -------------------------------------------------

    def check_usb_devices(self) -> Tuple[bool, str]:
        """Check that expected USB device symlinks exist.

        Returns
        -------
        (passed, message)
        """
        missing: List[str] = []
        for dev in self._usb_devices:
            if not os.path.exists(dev):
                missing.append(dev)

        if not missing:
            return True, f"All {len(self._usb_devices)} USB devices present"

        return (
            False,
            f"Missing {len(missing)}/{len(self._usb_devices)} USB devices: "
            + ", ".join(missing),
        )

    def check_disk_space(
        self, path: str = "/", min_gb: float = 10.0
    ) -> Tuple[bool, str]:
        """Check available disk space.

        Parameters
        ----------
        path : str
            Filesystem path to check.
        min_gb : float
            Minimum required free space in GiB.

        Returns
        -------
        (passed, message)
        """
        try:
            usage = shutil.disk_usage(path)
        except OSError as exc:
            return False, f"Cannot stat '{path}': {exc}"

        free_gb = usage.free / (1024 ** 3)
        total_gb = usage.total / (1024 ** 3)
        if free_gb >= min_gb:
            return True, f"Disk OK: {free_gb:.1f} GiB free / {total_gb:.1f} GiB total"
        return (
            False,
            f"Low disk space: {free_gb:.1f} GiB free (need {min_gb:.1f} GiB) "
            f"/ {total_gb:.1f} GiB total",
        )

    def check_memory(
        self, min_available_gb: float = 2.0
    ) -> Tuple[bool, str]:
        """Check available system memory (Linux only).

        Parses ``/proc/meminfo`` to obtain the *MemAvailable* field.

        Parameters
        ----------
        min_available_gb : float
            Minimum acceptable available memory in GiB.

        Returns
        -------
        (passed, message)
        """
        if platform.system() != "Linux":
            return True, "Memory check skipped (non-Linux platform)"

        try:
            with open("/proc/meminfo", "r") as f:
                meminfo = f.read()
        except OSError as exc:
            return False, f"Cannot read /proc/meminfo: {exc}"

        mem_total_kb: Optional[int] = None
        mem_available_kb: Optional[int] = None
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                mem_total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                mem_available_kb = int(line.split()[1])

        if mem_available_kb is None:
            return False, "Could not parse MemAvailable from /proc/meminfo"

        available_gb = mem_available_kb / (1024 ** 2)
        total_gb = (mem_total_kb / (1024 ** 2)) if mem_total_kb else 0.0

        if available_gb >= min_available_gb:
            return (
                True,
                f"Memory OK: {available_gb:.1f} GiB available / {total_gb:.1f} GiB total",
            )
        return (
            False,
            f"Low memory: {available_gb:.1f} GiB available "
            f"(need {min_available_gb:.1f} GiB) / {total_gb:.1f} GiB total",
        )

    # --- Aggregate ---------------------------------------------------------

    def run_all_checks(self) -> List[Tuple[str, bool, str]]:
        """Run every health check and return the results.

        Returns
        -------
        list of (check_name, passed, message)
        """
        results: List[Tuple[str, bool, str]] = []

        passed, msg = self.check_usb_devices()
        results.append(("usb_devices", passed, msg))

        passed, msg = self.check_disk_space()
        results.append(("disk_space", passed, msg))

        passed, msg = self.check_memory()
        results.append(("memory", passed, msg))

        return results

    def summary(self) -> str:
        """Return a formatted multi-line health report."""
        checks = self.run_all_checks()
        lines: List[str] = []
        lines.append("┌───────────────────────────────────────────────────────┐")
        lines.append("│                System Health Check                    │")
        lines.append("├───────────────────────────────────────────────────────┤")

        all_passed = True
        for name, passed, msg in checks:
            icon = "✓" if passed else "✗"
            if not passed:
                all_passed = False
            lines.append(f"│  {icon} {name:<16s}: {msg:<34s} │")

        lines.append("├───────────────────────────────────────────────────────┤")
        overall = "ALL CHECKS PASSED" if all_passed else "SOME CHECKS FAILED"
        lines.append(f"│  Overall: {overall:<43s} │")
        lines.append("└───────────────────────────────────────────────────────┘")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# EpisodeQualityMetrics
# ---------------------------------------------------------------------------

class EpisodeQualityMetrics:
    """Assess recording quality of a collected episode.

    Parameters
    ----------
    dt_history : array-like
        Array of shape ``(N, 3)`` where each row is
        ``[get_action_start, get_action_end, step_env_end]`` — wall-clock
        timestamps in seconds (e.g. from ``time.monotonic``).
    """

    def __init__(self, dt_history: Union[List, np.ndarray]) -> None:
        self._dt = np.asarray(dt_history, dtype=np.float64)
        if self._dt.ndim == 1:
            # Allow flat list — reshape to (N/3, 3)
            self._dt = self._dt.reshape(-1, 3)
        if self._dt.ndim != 2 or self._dt.shape[1] != 3:
            raise ValueError(
                f"dt_history must have shape (N, 3), got {self._dt.shape}"
            )

    # --- Timing columns (convenience) -------------------------------------

    @property
    def _loop_starts(self) -> np.ndarray:
        """Get-action-start timestamps (column 0)."""
        return self._dt[:, 0]

    @property
    def _loop_periods(self) -> np.ndarray:
        """Per-iteration loop period (interval between successive starts)."""
        return np.diff(self._loop_starts)

    # --- Frequency properties ---------------------------------------------

    @property
    def frequency_mean(self) -> float:
        """Mean loop frequency in Hz."""
        periods = self._loop_periods
        if len(periods) == 0:
            return 0.0
        mean_dt = float(np.mean(periods))
        if mean_dt <= 0:
            return 0.0
        return 1.0 / mean_dt

    @property
    def frequency_std(self) -> float:
        """Standard deviation of instantaneous frequency in Hz."""
        periods = self._loop_periods
        if len(periods) < 2:
            return 0.0
        freqs = 1.0 / periods[periods > 0]
        if len(freqs) < 2:
            return 0.0
        return float(np.std(freqs, ddof=1))

    # --- Jitter -----------------------------------------------------------

    @property
    def jitter_ms(self) -> float:
        """Jitter: standard deviation of loop period in milliseconds."""
        periods = self._loop_periods
        if len(periods) < 2:
            return 0.0
        return float(np.std(periods, ddof=1)) * 1000.0

    # --- Dropped frames ---------------------------------------------------

    def dropped_frames(self, threshold_factor: float = 2.0) -> int:
        """Count frames where the loop period exceeds a threshold.

        A frame is considered *dropped* when its period is more than
        ``threshold_factor`` × the median period.

        Parameters
        ----------
        threshold_factor : float
            Multiplicative factor applied to the median period.

        Returns
        -------
        int
            Number of dropped frames.
        """
        periods = self._loop_periods
        if len(periods) == 0:
            return 0
        median_dt = float(np.median(periods))
        threshold = threshold_factor * median_dt
        return int(np.sum(periods > threshold))

    # --- Acceptability check -----------------------------------------------

    def is_acceptable(self, min_freq: float = 42.0) -> bool:
        """Return ``True`` if the episode meets minimum quality standards.

        Parameters
        ----------
        min_freq : float
            Minimum acceptable mean frequency in Hz.
        """
        return self.frequency_mean >= min_freq

    # --- Reporting ---------------------------------------------------------

    def summary(self) -> str:
        """Return a formatted episode quality summary."""
        n = len(self._dt)
        acceptable = self.is_acceptable()
        status = "✓ ACCEPTABLE" if acceptable else "✗ UNACCEPTABLE"

        lines: List[str] = []
        lines.append("┌────────────────────────────────────────────────────┐")
        lines.append("│             Episode Quality Metrics                │")
        lines.append("├────────────────────────────────────────────────────┤")
        lines.append(f"│  Frames recorded : {n:<31d} │")
        lines.append(f"│  Mean frequency  : {self.frequency_mean:8.1f} Hz{' ' * 20}│")
        lines.append(f"│  Frequency σ     : {self.frequency_std:8.1f} Hz{' ' * 20}│")
        lines.append(f"│  Jitter (σ)      : {self.jitter_ms:8.2f} ms{' ' * 20}│")
        lines.append(f"│  Dropped frames  : {self.dropped_frames():<31d} │")
        lines.append(f"│  Status          : {status:<31s} │")
        lines.append("└────────────────────────────────────────────────────┘")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Combined report
# ---------------------------------------------------------------------------

def format_diagnostics_report(
    profiler: PerformanceProfiler,
    health_check: SystemHealthCheck,
    quality_metrics: Optional[EpisodeQualityMetrics] = None,
) -> str:
    """Combine all diagnostics into a single rich-text-compatible report.

    Uses box-drawing characters and includes a timestamp.

    Parameters
    ----------
    profiler : PerformanceProfiler
        The active control-loop profiler.
    health_check : SystemHealthCheck
        System health checker.
    quality_metrics : EpisodeQualityMetrics, optional
        Episode quality info (may be ``None`` if no episode is loaded).

    Returns
    -------
    str
        Multi-line formatted diagnostics report.
    """
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    width = 65

    sections: List[str] = []

    # Header
    sections.append("╔" + "═" * width + "╗")
    title = "ALOHA Diagnostics Report"
    sections.append("║" + title.center(width) + "║")
    sections.append("║" + f"Generated: {now}".center(width) + "║")
    sections.append("╠" + "═" * width + "╣")

    # Performance profiler section
    sections.append("║" + " Performance Profiler".ljust(width) + "║")
    sections.append("╟" + "─" * width + "╢")
    for line in profiler.report().splitlines():
        # Indent and pad the profiler output within the outer box
        content = f"  {line}"
        sections.append("║" + content.ljust(width) + "║")

    sections.append("╠" + "═" * width + "╣")

    # System health section
    sections.append("║" + " System Health".ljust(width) + "║")
    sections.append("╟" + "─" * width + "╢")
    for line in health_check.summary().splitlines():
        content = f"  {line}"
        sections.append("║" + content.ljust(width) + "║")

    # Episode quality (optional)
    if quality_metrics is not None:
        sections.append("╠" + "═" * width + "╣")
        sections.append("║" + " Episode Quality".ljust(width) + "║")
        sections.append("╟" + "─" * width + "╢")
        for line in quality_metrics.summary().splitlines():
            content = f"  {line}"
            sections.append("║" + content.ljust(width) + "║")

    # Footer
    sections.append("╚" + "═" * width + "╝")

    return "\n".join(sections)
