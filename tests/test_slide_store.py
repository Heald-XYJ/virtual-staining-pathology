"""slide_store 单元测试：流式落盘 + MD5、路径越界、空文件/坏图、read_region。"""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from PIL import Image

from backend.app.core.errors import (
    ArtifactError,
    ErrorCode,
    MediaError,
    ValidationError,
    VirtualStainingError,
)
from backend.app.pipeline.slide_store import (
    read_region,
    store_slide,
    validate_cleaned_path,
)
from tests.helpers import make_settings, write_png

_NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
_TASK_ID = "0f8fad5b-d9cb-469f-a165-70867728950e"


class SlideStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp)
        self.src = write_png(self.settings.upload_clean_dir / "a.png", size=(64, 32))

    def test_store_slide_success(self):
        expected = hashlib.md5(self.src.read_bytes()).hexdigest()
        src_size = self.src.stat().st_size
        stored = store_slide(_TASK_ID, str(self.src), expected, self.settings, _NOW)
        self.assertEqual(stored.md5, expected)
        self.assertEqual(stored.size_bytes, src_size)
        # 落盘成功后默认顺手删掉上游 cleaned 文件（D-11）
        self.assertFalse(self.src.exists())
        self.assertEqual((stored.width, stored.height), (64, 32))
        self.assertEqual(
            stored.retain_until, _NOW + timedelta(days=self.settings.retain_days)
        )
        path = Path(stored.storage_path)
        self.assertTrue(path.is_file())
        self.assertEqual(path.name, "slide.png")
        # 原子改名后不残留 .part
        self.assertEqual([p.name for p in path.parent.iterdir()], ["slide.png"])

    def test_md5_optional_and_case_insensitive(self):
        expected = hashlib.md5(self.src.read_bytes()).hexdigest().upper()
        stored = store_slide(_TASK_ID, str(self.src), expected, self.settings, _NOW)
        self.assertEqual(stored.md5, expected.lower())
        # 不传 md5 也能落盘，md5 由本模块回填
        # 第二份要另造源文件：上一份已随落盘成功被删（D-11）
        src2 = write_png(self.settings.upload_clean_dir / "b.png", size=(64, 32))
        stored2 = store_slide(
            "11111111-2222-3333-4444-555555555555", str(src2), None, self.settings, _NOW
        )
        self.assertEqual(stored2.md5, expected.lower())

    def test_md5_mismatch_fails_and_cleans_part(self):
        with self.assertRaises(ArtifactError) as ctx:
            store_slide(_TASK_ID, str(self.src), "0" * 32, self.settings, _NOW)
        self.assertEqual(ctx.exception.code, ErrorCode.MD5_MISMATCH)
        self.assertTrue(ctx.exception.retryable)
        slide_dir = self.settings.storage_root / _TASK_ID / "slide"
        self.assertEqual(list(slide_dir.iterdir()), [])  # 半截文件已清掉
        self.assertTrue(self.src.exists())  # 失败路径不删上游 cleaned 文件

    def test_path_outside_upload_dir_rejected(self):
        outside = write_png(self.tmp / "outside.png")
        with self.assertRaises(ArtifactError) as ctx:
            store_slide(_TASK_ID, str(outside), None, self.settings, _NOW)
        self.assertEqual(ctx.exception.code, ErrorCode.CLEANED_PATH_INVALID)

    def test_path_traversal_rejected(self):
        sneaky = str(self.settings.upload_clean_dir / ".." / "outside.png")
        write_png(self.tmp / "outside.png")
        with self.assertRaises(ArtifactError) as ctx:
            store_slide(_TASK_ID, sneaky, None, self.settings, _NOW)
        self.assertEqual(ctx.exception.code, ErrorCode.CLEANED_PATH_INVALID)

    def test_missing_file_rejected(self):
        with self.assertRaises(ArtifactError) as ctx:
            store_slide(
                _TASK_ID,
                str(self.settings.upload_clean_dir / "nope.png"),
                None,
                self.settings,
                _NOW,
            )
        self.assertEqual(ctx.exception.code, ErrorCode.CLEANED_PATH_INVALID)

    def test_relative_path_resolved_against_upload_dir(self):
        resolved = validate_cleaned_path("a.png", self.settings)
        self.assertEqual(resolved, self.src.resolve())

    def test_empty_file_is_unreadable(self):
        empty = self.settings.upload_clean_dir / "empty.png"
        empty.write_bytes(b"")
        with self.assertRaises(MediaError) as ctx:
            store_slide(_TASK_ID, str(empty), None, self.settings, _NOW)
        self.assertEqual(ctx.exception.code, ErrorCode.IMAGE_UNREADABLE)

    def test_broken_image_is_unreadable(self):
        broken = self.settings.upload_clean_dir / "broken.png"
        broken.write_bytes(b"not an image at all")
        with self.assertRaises(MediaError) as ctx:
            store_slide(_TASK_ID, str(broken), None, self.settings, _NOW)
        self.assertEqual(ctx.exception.code, ErrorCode.IMAGE_UNREADABLE)
        slide_dir = self.settings.storage_root / _TASK_ID / "slide"
        self.assertEqual(list(slide_dir.glob("slide*")), [])
        self.assertTrue(broken.exists())  # 失败路径不删上游 cleaned 文件

    def test_cleaned_file_kept_when_switch_off(self):
        """DELETE_CLEANED_AFTER_STORE=false：成功落盘也不动上游 cleaned 文件。"""
        settings = make_settings(
            self.tmp / "keep_clean", delete_cleaned_after_store=False
        )
        src = write_png(settings.upload_clean_dir / "keep.png", size=(64, 32))
        stored = store_slide(_TASK_ID, str(src), None, settings, _NOW)
        self.assertTrue(Path(stored.storage_path).is_file())
        self.assertTrue(src.exists())

    def test_delete_failure_logs_warning_without_failing_store(self):
        """删不掉 cleaned 文件（被占用等）只记 warning，已落盘的任务不受影响。"""
        with (
            mock.patch.object(Path, "unlink", side_effect=PermissionError("locked")),
            self.assertLogs(
                "backend.app.pipeline.slide_store", level="WARNING"
            ) as logs,
        ):
            stored = store_slide(_TASK_ID, str(self.src), None, self.settings, _NOW)
        self.assertTrue(Path(stored.storage_path).is_file())
        self.assertTrue(self.src.exists())
        self.assertIn("cleaned", "\n".join(logs.output))

    def test_invalid_task_id_rejected(self):
        for bad_id in ("../evil", "", ".", "not-a-uuid", _TASK_ID.upper()):
            with self.subTest(task_id=bad_id), self.assertRaises(ValidationError):
                store_slide(bad_id, str(self.src), None, self.settings, _NOW)


class ReadRegionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.settings = make_settings(self.tmp)
        # 让每列的像素值 = 列号，便于验证坐标映射
        img = Image.new("L", (100, 80))
        img.putdata([x for _ in range(80) for x in range(100)])
        self.path = self.settings.upload_clean_dir / "grad.png"
        img.save(self.path)

    def test_read_region_maps_coordinates(self):
        region = read_region(self.path, 10, 20, 30, 40)
        self.assertEqual(region.shape, (40, 30))
        self.assertEqual(int(region[0][0]), 10)
        self.assertEqual(int(region[0][29]), 39)
        self.assertEqual(int(region[39][0]), 10)
        self.assertEqual(int(region[39][29]), 39)

    def test_out_of_bounds_rejected(self):
        with self.assertRaises(ValidationError):
            read_region(self.path, 90, 0, 20, 10)
        with self.assertRaises(ValidationError):
            read_region(self.path, -1, 0, 10, 10)
        with self.assertRaises(ValidationError):
            read_region(self.path, 0, 0, 0, 10)

    def test_pyramid_level_not_supported(self):
        with self.assertRaises(VirtualStainingError) as ctx:
            read_region(self.path, 0, 0, 10, 10, level=1)
        self.assertEqual(ctx.exception.code, ErrorCode.UNSUPPORTED_PYRAMID_LEVEL)


if __name__ == "__main__":
    unittest.main()
