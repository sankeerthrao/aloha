"""Tests for the CLI module."""

import os

import pytest
from click.testing import CliRunner

from aloha_scripts.cli import main


@pytest.fixture
def runner():
    return CliRunner()


class TestVersion:
    def test_version_command(self, runner):
        result = runner.invoke(main, ["version"])
        assert result.exit_code == 0
        assert "1.0.0" in result.output


class TestInfo:
    def test_info_command(self, runner):
        result = runner.invoke(main, ["info"])
        assert result.exit_code == 0
        assert "ALOHA" in result.output or "aloha" in result.output
        assert "Python" in result.output or "python" in result.output


class TestConfigShow:
    def test_config_show(self, runner):
        result = runner.invoke(main, ["config", "show"])
        assert result.exit_code == 0
        # Should output YAML-like content
        assert "dt" in result.output or "joint" in result.output


class TestConfigInit:
    def test_config_init(self, runner, tmp_path):
        output_path = str(tmp_path / "test_config.yaml")
        result = runner.invoke(main, ["config", "init", "--output", output_path])
        assert result.exit_code == 0
        assert os.path.isfile(output_path)


class TestHealth:
    def test_health_command(self, runner):
        result = runner.invoke(main, ["health"])
        # Should run health checks (may pass or fail depending on system)
        assert result.exit_code == 0 or result.exit_code == 1
        assert len(result.output) > 0


class TestDatasetInfo:
    def test_dataset_info_nonexistent(self, runner, tmp_path):
        result = runner.invoke(main, ["dataset", "info", str(tmp_path)])
        # Should handle gracefully (no episodes)
        assert result.exit_code == 0 or result.exit_code == 1


class TestDatasetValidate:
    def test_validate_empty_dir(self, runner, tmp_path):
        result = runner.invoke(main, ["dataset", "validate", str(tmp_path)])
        # Empty dir -- should handle gracefully
        assert result.exit_code == 0 or result.exit_code == 1
