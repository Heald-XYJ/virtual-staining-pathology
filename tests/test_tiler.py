"""tiler 单元测试：网格坐标、重叠率、补边标记、背景跳过、单块失败重试、manifest 往返。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from backend.app.core.errors import ErrorCode, ValidationError, VirtualStainingError
from backend.app.pipeline.tiler import TileManifest, extract_tiles, plan_tiles
from tests.helpers import make_settings, write_png

_TASK_ID = "0f8fad5b-d9cb-469f-a165-70867728950e"


class PlanTilesTests(unittest.TestCase):
    def test_grid_coordinates_512_64(self):
        """stride=448：cols=ceil((1000-64)/448)=3，rows=ceil((800-64)/448)=2。"""
        plans = plan_tiles(1000, 800, 512, 64)
        self.assertEqual(len(plans), 6)
        self.assertEqual(
            [p.tile_id for p in plans[:3]],
            ["L0_0000_0000", "L0_0000_0001", "L0_0000_0002"],
        )
        first, second, third = plans[0], plans[1], plans[2]
        self.assertEqual((first.x0, first.y0, first.x1, first.y1), (0, 0, 512, 512))
        self.assertEqual((second.x0, second.x1), (448, 960))
        self.assertEqual((third.x0, third.x1), (896, 1000))
        self.assertFalse(first.padded)
        self.assertIsNone(first.padded_px)
        self.assertTrue(third.padded)
        self.assertEqual(
            third.padded_px, {"left": 0, "top": 0, "right": 408, "bottom": 0}
        )
        last = plans[-1]
        self.assertEqual((last.x0, last.y0, last.x1, last.y1), (896, 448, 1000, 800))
        self.assertEqual(
            last.padded_px, {"left": 0, "top": 0, "right": 408, "bottom": 160}
        )

    def test_overlap_is_10_to_20_percent(self):
        plans = plan_tiles(2000, 2000, 512, 64)
        actual_overlap = plans[0].x1 - plans[1].x0
        self.assertEqual(actual_overlap, 64)
        self.assertTrue(0.10 <= actual_overlap / 512 <= 0.20)
        # 512 时允许 52~102 的边界值
        for overlap in (52, 64, 102):
            plans = plan_tiles(100, 100, 512, overlap)
            self.assertEqual(plans[0].overlap, overlap)
        for overlap in (51, 103):
            with self.assertRaises(ValidationError):
                plan_tiles(100, 100, 512, overlap)

    def test_small_image_single_padded_tile(self):
        plans = plan_tiles(100, 50, 512, 64)
        self.assertEqual(len(plans), 1)
        self.assertEqual(
            plans[0].padded_px, {"left": 0, "top": 0, "right": 412, "bottom": 462}
        )

    def test_pyramid_level_not_supported(self):
        with self.assertRaises(VirtualStainingError) as ctx:
            plan_tiles(100, 100, 512, 64, level=1)
        self.assertEqual(ctx.exception.code, ErrorCode.UNSUPPORTED_PYRAMID_LEVEL)

    def test_invalid_arguments_rejected(self):
        with self.assertRaises(ValidationError):
            plan_tiles(0, 100, 512, 64)
        with self.assertRaises(ValidationError):
            plan_tiles(100, 100, 0, 64)


class ExtractTilesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.out_dir = self.tmp / "task"

    def _extract(
        self,
        size: tuple[int, int] = (700, 600),
        color: tuple[int, int, int] = (128, 128, 128),
        **overrides,
    ) -> tuple[TileManifest, list]:
        slide = write_png(self.tmp / "slide.png", size=size, color=color)
        settings = make_settings(self.tmp, **overrides)
        plans = plan_tiles(size[0], size[1], settings.tile_size, settings.tile_overlap)
        return extract_tiles(_TASK_ID, slide, plans, self.out_dir, settings), plans

    def test_extract_writes_tiles_and_manifest(self):
        manifest, plans = self._extract()
        self.assertEqual(manifest.tiles_total, len(plans))
        self.assertEqual(manifest.tiles_total, 4)
        self.assertEqual(manifest.tiles_failed, 0)
        self.assertEqual(manifest.tiles_skipped, 0)
        self.assertEqual((manifest.rows, manifest.cols), (2, 2))
        self.assertEqual((manifest.image_width, manifest.image_height), (700, 600))
        self.assertEqual(manifest.channels, 1)  # 默认 TILE_CHANNELS=1 → 灰度
        for entry in manifest.tiles:
            self.assertIsNotNone(entry.tile_path)
            path = self.out_dir / entry.tile_path
            self.assertTrue(path.is_file())
            with Image.open(path) as img:
                self.assertEqual(img.size, (512, 512))  # 边缘块已补到 tileSize
                self.assertEqual(img.mode, "L")  # 默认 TILE_CHANNELS=1 → 灰度
        manifest_path = self.out_dir / "tiles" / "manifest.json"
        self.assertTrue(manifest_path.is_file())
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(data["tilesTotal"], 4)
        self.assertEqual(data["tileSpec"]["channels"], 1)

    def test_padded_edge_tile_is_zero_filled(self):
        manifest, _ = self._extract()
        entry = next(t for t in manifest.tiles if t.tile_id == "L0_0000_0001")
        self.assertTrue(entry.padded)
        self.assertEqual(entry.padded_px["right"], 260)
        with Image.open(self.out_dir / entry.tile_path) as img:
            self.assertEqual(img.getpixel((0, 0)), 128)
            self.assertEqual(img.getpixel((511, 0)), 0)  # 补出来的区域填 0

    def test_background_tiles_are_skipped_but_keep_slot(self):
        manifest, _ = self._extract(color=(255, 255, 255))
        self.assertEqual(manifest.tiles_skipped, manifest.tiles_total)
        self.assertEqual(manifest.tiles_failed, 0)
        for entry in manifest.tiles:
            self.assertTrue(entry.skipped)
            self.assertEqual(entry.reason, "background")
            self.assertIsNone(entry.tile_path)
        self.assertEqual(list((self.out_dir / "tiles" / "L0").glob("*.png")), [])

    def test_bg_skip_disabled_writes_background_tiles(self):
        manifest, _ = self._extract(color=(255, 255, 255), bg_skip_enabled=False)
        self.assertEqual(manifest.tiles_skipped, 0)
        self.assertEqual(
            sum(1 for t in manifest.tiles if t.tile_path), manifest.tiles_total
        )

    def test_rgb_channel_mode(self):
        manifest, _ = self._extract(size=(300, 300), tile_channels=3)
        self.assertEqual(manifest.channels, 3)  # manifest 如实记录通道数，供模型侧对齐
        with Image.open(self.out_dir / manifest.tiles[0].tile_path) as img:
            self.assertEqual(img.mode, "RGB")

    def test_single_tile_failure_is_retried_and_isolated(self):
        original_save = Image.Image.save
        attempts = {"count": 0}

        def flaky_save(self, fp, format=None, **params):  # 对应 PIL 的签名
            if "L0_0000_0001" in str(fp):
                attempts["count"] += 1
                raise OSError("模拟磁盘写失败")
            return original_save(self, fp, format, **params)

        with mock.patch.object(Image.Image, "save", flaky_save):
            manifest, _ = self._extract()

        self.assertEqual(attempts["count"], 2)  # 首次 + 重试 1 次
        self.assertEqual(manifest.tiles_failed, 1)
        failed = [t for t in manifest.tiles if t.error]
        self.assertEqual([t.tile_id for t in failed], ["L0_0000_0001"])
        self.assertIsNone(failed[0].tile_path)
        self.assertFalse(failed[0].skipped)
        # 其余块与 manifest 照常产出
        self.assertEqual(sum(1 for t in manifest.tiles if t.tile_path), 3)
        self.assertTrue((self.out_dir / "tiles" / "manifest.json").is_file())

    def test_manifest_round_trip(self):
        manifest, _ = self._extract()
        data = json.loads(
            (self.out_dir / "tiles" / "manifest.json").read_text(encoding="utf-8")
        )
        again = TileManifest.from_dict(data)
        self.assertEqual(again.to_dict(), manifest.to_dict())
        self.assertEqual(again.tiles_total, manifest.tiles_total)

    def test_manifest_without_channels_defaults_to_gray(self):
        """老 manifest 没有 tileSpec.channels 时按 1（灰度）兜底，不炸。"""
        manifest, _ = self._extract()
        data = manifest.to_dict()
        del data["tileSpec"]["channels"]
        again = TileManifest.from_dict(data)
        self.assertEqual(again.channels, 1)

    def test_plan_out_of_bounds_rejected(self):
        slide = write_png(self.tmp / "small.png", size=(100, 100))
        settings = make_settings(self.tmp)
        plans = plan_tiles(200, 200, 512, 64)  # 计划按 200x200 规划，但影像只有 100x100
        with self.assertRaises(ValidationError):
            extract_tiles(_TASK_ID, slide, plans, self.out_dir, settings)

    def test_empty_plans_rejected(self):
        slide = write_png(self.tmp / "slide.png", size=(64, 64))
        settings = make_settings(self.tmp)
        with self.assertRaises(ValidationError):
            extract_tiles(_TASK_ID, slide, [], self.out_dir, settings)


if __name__ == "__main__":
    unittest.main()
