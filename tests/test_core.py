"""核心工具单元测试：环境变量配置装载与 UUID v4 任务 ID 生成。"""

from __future__ import annotations

import os
import tempfile
import unittest
import uuid
from dataclasses import FrozenInstanceError
from pathlib import Path

from backend.app.core.config import load_settings
from backend.app.core.ids import new_task_id

# 项目根：目录类配置的相对路径都按它解析（独立算一遍，不复用被测模块里的私有常量）
_ROOT = Path(__file__).resolve().parents[1]


class LoadSettingsTests(unittest.TestCase):
    def test_defaults(self):
        settings = load_settings({})
        self.assertEqual(settings.storage_root, _ROOT / "data" / "tasks")
        self.assertEqual(settings.upload_clean_dir, _ROOT / "uploads" / "cleaned")
        self.assertTrue(settings.storage_root.is_absolute())
        self.assertTrue(settings.upload_clean_dir.is_absolute())
        self.assertEqual(settings.device_policy, "auto")
        self.assertEqual(settings.tile_size, 512)
        self.assertEqual(settings.tile_overlap, 64)
        self.assertEqual(settings.choice_timeout_s, 60)
        self.assertIsNone(settings.network_probe_target)
        self.assertTrue(settings.network_required)
        self.assertEqual(settings.model_version_default, "v1")
        self.assertTrue(settings.delete_cleaned_after_store)

    def test_reads_all_environment_variables(self):
        settings = load_settings(
            {
                "STORAGE_ROOT": "data/custom_tasks",
                "UPLOAD_CLEAN_DIR": "data/custom_clean",
                "DEVICE": "CPU",
                "TILE_SIZE": "256",
                "TILE_OVERLAP": "32",
                "TILE_CHANNELS": "3",
                "BG_SKIP_ENABLED": "false",
                "BG_MIN_FOREGROUND": "0.05",
                "GPU_CONCURRENT_LIMIT": "2",
                "CPU_CONCURRENT_LIMIT": "3",
                "RETAIN_DAYS": "10",
                "CLEANUP_INTERVAL_MIN": "30",
                "RENDER_TIMEOUT_MIN": "90",
                "CHOICE_TIMEOUT_S": "0",
                "NETWORK_PROBE_TARGET": "example.com:443",
                "NETWORK_PROBE_TIMEOUT_S": "1.5",
                "NETWORK_REQUIRED": "false",
                "MODEL_VERSION_DEFAULT": "v2",
                "DELETE_CLEANED_AFTER_STORE": "false",
            }
        )
        self.assertEqual(settings.storage_root, _ROOT / "data" / "custom_tasks")
        self.assertEqual(settings.upload_clean_dir, _ROOT / "data" / "custom_clean")
        self.assertEqual(settings.device_policy, "cpu")
        self.assertEqual(settings.tile_size, 256)
        self.assertEqual(settings.tile_overlap, 32)
        self.assertEqual(settings.tile_channels, 3)
        self.assertFalse(settings.bg_skip_enabled)
        self.assertEqual(settings.bg_min_foreground, 0.05)
        self.assertEqual(settings.gpu_concurrent_limit, 2)
        self.assertEqual(settings.cpu_concurrent_limit, 3)
        self.assertEqual(settings.retain_days, 10)
        self.assertEqual(settings.cleanup_interval_min, 30)
        self.assertEqual(settings.render_timeout_min, 90)
        self.assertEqual(settings.choice_timeout_s, 0)
        self.assertEqual(settings.network_probe_target, "example.com:443")
        self.assertEqual(settings.network_probe_timeout_s, 1.5)
        self.assertFalse(settings.network_required)
        self.assertEqual(settings.model_version_default, "v2")
        self.assertFalse(settings.delete_cleaned_after_store)

    def test_relative_dirs_follow_project_root_not_cwd(self):
        """从别的 cwd 装载：相对路径仍按项目根解析，两套配置才对得上同一个目录。"""
        old_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                settings = load_settings({})
            finally:
                os.chdir(old_cwd)
        self.assertEqual(settings.storage_root, _ROOT / "data" / "tasks")
        self.assertEqual(settings.upload_clean_dir, _ROOT / "uploads" / "cleaned")

    def test_absolute_dirs_are_kept(self):
        """绝对路径原样保留（部署时目录可以挪到项目根之外）。"""
        with tempfile.TemporaryDirectory() as tmp:
            settings = load_settings({"STORAGE_ROOT": tmp, "UPLOAD_CLEAN_DIR": tmp})
            self.assertEqual(settings.storage_root, Path(tmp).resolve())
            self.assertEqual(settings.upload_clean_dir, Path(tmp).resolve())

    def test_blank_numeric_values_fall_back_to_defaults(self):
        settings = load_settings(
            {"TILE_SIZE": "  ", "CHOICE_TIMEOUT_S": "", "MODEL_VERSION_DEFAULT": "  "}
        )
        self.assertEqual(settings.tile_size, 512)
        self.assertEqual(settings.choice_timeout_s, 60)
        self.assertEqual(settings.model_version_default, "v1")

    def test_invalid_values_fail_fast(self):
        for env in (
            {"DEVICE": "tpu"},
            {"TILE_SIZE": "abc"},
            {"BG_SKIP_ENABLED": "maybe"},
            {"NETWORK_PROBE_TIMEOUT_S": "fast"},
            {"NETWORK_REQUIRED": "maybe"},
            {"DELETE_CLEANED_AFTER_STORE": "maybe"},
        ):
            with self.subTest(env=env), self.assertRaises(ValueError):
                load_settings(env)

    def test_settings_are_frozen(self):
        settings = load_settings({})
        with self.assertRaises(FrozenInstanceError):
            settings.tile_size = 1024  # type: ignore[misc]


class TaskIdTests(unittest.TestCase):
    def test_new_task_id_is_unique_uuid_v4(self):
        ids = [new_task_id() for _ in range(50)]
        self.assertEqual(len(set(ids)), 50)
        for value in ids:
            self.assertEqual(value, value.lower())
            self.assertEqual(str(uuid.UUID(value)), value)
            self.assertEqual(uuid.UUID(value).version, 4)


if __name__ == "__main__":
    unittest.main()
