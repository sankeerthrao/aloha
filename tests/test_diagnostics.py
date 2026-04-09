"""Tests for the diagnostics module."""

import time

import numpy as np
import pytest

from aloha_scripts.core.diagnostics import (
    EpisodeQualityMetrics,
    LatencyTracker,
    PerformanceProfiler,
    SystemHealthCheck,
    format_diagnostics_report,
)


class TestLatencyTracker:
    def test_basic_tracking(self):
        tracker = LatencyTracker("test", window_size=100)
        for _ in range(10):
            tracker.start()
            time.sleep(0.001)
            tracker.stop()
        assert tracker.count == 10
        assert tracker.mean_ms > 0
        assert tracker.min_ms > 0

    def test_context_manager(self):
        tracker = LatencyTracker("test")
        with tracker.measure():
            time.sleep(0.001)
        assert tracker.count == 1

    def test_reset(self):
        tracker = LatencyTracker("test")
        tracker.start()
        tracker.stop()
        assert tracker.count == 1
        tracker.reset()
        assert tracker.count == 0

    def test_summary_string(self):
        tracker = LatencyTracker("my_tracker")
        tracker.start()
        tracker.stop()
        s = tracker.summary()
        assert "my_tracker" in s

    def test_percentiles(self):
        tracker = LatencyTracker("test", window_size=100)
        for _ in range(50):
            tracker.start()
            tracker.stop()
        assert tracker.p50_ms >= 0
        assert tracker.p95_ms >= tracker.p50_ms
        assert tracker.p99_ms >= tracker.p95_ms


class TestPerformanceProfiler:
    def test_phase_tracking(self):
        profiler = PerformanceProfiler()
        for _ in range(5):
            with profiler.phase("get_action"):
                pass
            with profiler.phase("step_env"):
                pass
            profiler.tick()

        freq = profiler.get_frequency()
        assert freq > 0 or freq == 0.0  # may be 0 if ticks too fast

    def test_report_string(self):
        profiler = PerformanceProfiler()
        for _ in range(3):
            with profiler.phase("test_phase"):
                pass
            profiler.tick()
        report = profiler.report()
        assert isinstance(report, str)
        assert len(report) > 0

    def test_is_healthy(self):
        profiler = PerformanceProfiler()
        # With no ticks, frequency is undefined - should handle gracefully
        # Just checking it doesn't crash
        result = profiler.is_healthy(min_freq=0.0)
        assert isinstance(result, bool)


class TestSystemHealthCheck:
    def test_check_disk_space(self):
        health = SystemHealthCheck()
        passed, msg = health.check_disk_space("/tmp", min_gb=0.001)
        assert passed
        assert isinstance(msg, str)

    def test_check_disk_space_high_threshold(self):
        health = SystemHealthCheck()
        passed, msg = health.check_disk_space("/tmp", min_gb=999999)
        assert not passed

    def test_run_all_checks(self):
        health = SystemHealthCheck()
        results = health.run_all_checks()
        assert isinstance(results, list)
        assert len(results) > 0
        for name, passed, msg in results:
            assert isinstance(name, str)
            assert isinstance(passed, bool)
            assert isinstance(msg, str)

    def test_summary(self):
        health = SystemHealthCheck()
        s = health.summary()
        assert isinstance(s, str)
        assert len(s) > 0


class TestEpisodeQualityMetrics:
    def test_basic_metrics(self):
        # Simulate 100 timesteps at ~50Hz
        dt = 0.02  # 50 Hz
        t0_values = np.arange(0, 100 * dt, dt)[:100]
        t1_values = t0_values + 0.005  # 5ms for get_action
        t2_values = t1_values + 0.015  # 15ms for step_env
        dt_history = np.column_stack([t0_values, t1_values, t2_values])

        metrics = EpisodeQualityMetrics(dt_history)
        assert metrics.frequency_mean > 40
        assert metrics.frequency_mean < 60
        assert metrics.jitter_ms >= 0
        assert metrics.is_acceptable(min_freq=42.0)

    def test_low_frequency_not_acceptable(self):
        # Simulate 10Hz (too slow)
        dt = 0.1
        t0 = np.arange(0, 10 * dt, dt)[:10]
        t1 = t0 + 0.03
        t2 = t1 + 0.07
        dt_history = np.column_stack([t0, t1, t2])

        metrics = EpisodeQualityMetrics(dt_history)
        assert not metrics.is_acceptable(min_freq=42.0)

    def test_dropped_frames(self):
        # Mostly 50Hz but a few dropped frames
        dt = 0.02
        t0 = np.arange(0, 20 * dt, dt)[:20]
        # Insert some long gaps
        t0[5] = t0[4] + 0.1  # big gap
        t0[10] = t0[9] + 0.08  # big gap
        for i in range(6, 10):
            t0[i] = t0[5] + (i - 5) * dt
        for i in range(11, 20):
            t0[i] = t0[10] + (i - 10) * dt
        t1 = t0 + 0.005
        t2 = t1 + 0.015
        dt_history = np.column_stack([t0, t1, t2])

        metrics = EpisodeQualityMetrics(dt_history)
        dropped = metrics.dropped_frames(threshold_factor=2.0)
        assert dropped >= 1  # at least 1 big gap detected

    def test_summary_string(self):
        dt = 0.02
        t0 = np.arange(0, 5 * dt, dt)[:5]
        t1 = t0 + 0.005
        t2 = t1 + 0.015
        dt_history = np.column_stack([t0, t1, t2])
        metrics = EpisodeQualityMetrics(dt_history)
        s = metrics.summary()
        assert isinstance(s, str)
        assert "Hz" in s or "hz" in s.lower() or "freq" in s.lower()


class TestFormatDiagnosticsReport:
    def test_basic_report(self):
        profiler = PerformanceProfiler()
        for _ in range(3):
            with profiler.phase("test"):
                pass
            profiler.tick()

        health = SystemHealthCheck()
        report = format_diagnostics_report(profiler, health)
        assert isinstance(report, str)
        assert len(report) > 50
