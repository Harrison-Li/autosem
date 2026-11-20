"""Focused checks; SCALEBAR_REAL_OCR=1 also exercises the installed OCR model."""
import os
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from autosem.engine import scalebar


def scene(text=None):
    image = Image.new("RGB", (640, 400), "black")
    draw = ImageDraw.Draw(image)
    # Pillow's rectangle includes both endpoints: 499 - 300 + 1 = 200.
    draw.rectangle((300, 330, 499, 335), fill="white")
    if text:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26)
        draw.text((400, 305), text, fill="white", font=font, anchor="mm")
    return np.asarray(image)


def tick_scene():
    rng = np.random.default_rng(32)
    texture = rng.integers(110, 236, (400, 640), dtype=np.uint8)
    image = Image.fromarray(texture).convert("RGB")
    draw = ImageDraw.Draw(image)
    for i, x in enumerate(range(250, 551, 30)):
        draw.rectangle((x, 330 + i % 2, x + 2, 340), fill="white")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
    draw.text((545, 355), "1.00 µm", fill="white", font=font, anchor="ra", stroke_width=1)
    return np.asarray(image)


class ScaleBarTests(unittest.TestCase):
    def test_pixel_width_includes_both_raster_endpoints(self):
        self.assertEqual(scalebar.find_bar(scene()), {"bar_px": 200, "bbox": [300, 330, 500, 336]})

    def test_equal_width_bars_prefer_lower_bar(self):
        image = scene().copy()
        image[40:46, 300:500] = 255
        self.assertEqual(scalebar.find_bar(image)["bbox"], [300, 330, 500, 336])

    def test_unicode_micrometers_and_decimal_comma(self):
        for text in ("2 µm", "2 μm", "2 um", "2 Μm"):
            with self.subTest(text=text):
                self.assertEqual(scalebar.parse_length(text)[2], 2000)
        self.assertEqual(scalebar.parse_length("1,5 nm")[2], 1.5)

    def test_invalid_values_do_not_become_physical_scales(self):
        for text in ("0 nm", "-100 nm", "−100 nm", "NaN nm", "inf nm", "1 0 5 nm", "9" * 400 + " m"):
            with self.subTest(text=text[:30]):
                self.assertIsNone(scalebar.parse_length(text))

    def test_instrument_lengths_are_not_scale_labels(self):
        for text in ("WD 4.3 mm", "WD: 4.3 mm", "WD4.3 mm", "Working distance 4.3 mm", "5kV 3 mm"):
            with self.subTest(text=text):
                self.assertIsNone(scalebar.parse_length(text))
        self.assertEqual(scalebar.parse_length("Scale: 100 nm")[2], 100)

    def test_nearest_valid_label_excludes_closer_working_distance(self):
        # The source crop starts at (204, 294), and is enlarged by 2.
        def box(y):
            return [[292, 2 * (y - 304)], [492, 2 * (y - 304)],
                    [492, 2 * (y - 284)], [292, 2 * (y - 284)]]

        results = [[box(326), "WD 4.3 mm", 0.99], [box(305), "100 nm", 0.95]]
        with patch.object(scalebar, "_ocr", return_value=lambda image: (results, None)):
            result = scalebar.detect_scale_bar(scene())
        self.assertEqual(result["text"], "100 nm")
        self.assertEqual(result["pixel_size_nm"], 0.5)
        self.assertEqual(len(result["texts"]), 2)

    def test_adjacent_ocr_fragments_form_one_label(self):
        fragments = [([[290, 2], [370, 2], [370, 42], [290, 42]], "100", 0.98),
                     ([[380, 2], [450, 2], [450, 42], [380, 42]], "nm", 0.93)]
        with patch.object(scalebar, "_ocr", return_value=lambda image: (fragments, None)):
            result = scalebar.detect_scale_bar(scene())
        self.assertEqual(result["text"], "100 nm")
        self.assertEqual(result["pixel_size_nm"], 0.5)
        self.assertEqual(result["confidence"], 0.93)

    def test_working_distance_fragments_do_not_become_scale(self):
        fragments = [([[230, 2], [280, 2], [280, 42], [230, 42]], "WD", 0.99),
                     ([[290, 2], [370, 2], [370, 42], [290, 42]], "4.3", 0.98),
                     ([[380, 2], [450, 2], [450, 42], [380, 42]], "mm", 0.93)]
        with patch.object(scalebar, "_ocr", return_value=lambda image: (fragments, None)):
            result = scalebar.detect_scale_bar(scene())
        self.assertNotIn("pixel_size_nm", result)

    def test_missing_bar_does_not_call_ocr_or_fabricate_scale(self):
        with patch.object(scalebar, "_ocr") as ocr:
            result = scalebar.detect_scale_bar(np.zeros((400, 640, 3), dtype=np.uint8))
        ocr.assert_not_called()
        self.assertFalse(result["found"])
        self.assertNotIn("pixel_size_nm", result)

    def test_missing_or_unreadable_ocr_does_not_fabricate_scale(self):
        for ocr in (None, lambda image: ([], None)):
            with self.subTest(ocr=ocr), patch.object(scalebar, "_ocr", return_value=ocr):
                result = scalebar.detect_scale_bar(scene())
            self.assertTrue(result["found"])
            self.assertEqual(result["bar_px"], 200)
            self.assertNotIn("pixel_size_nm", result)

    def test_conflicting_reads_and_lost_unit_prefix_keep_only_geometry(self):
        for readings in (("1 µm", "100 nm"), ("1 m", "1 m", "1 m")):
            outputs = []
            for text in readings:
                value, unit, nm = scalebar.parse_length(text)
                outputs.append((dict(text=text, value=value, unit=unit, length_nm=nm, confidence=0.99), []))
            with self.subTest(readings=readings), patch.object(scalebar, "_ocr", return_value=lambda *a, **kw: (None, None)), \
                    patch.object(scalebar, "_read_crop", side_effect=outputs):
                result = scalebar.detect_scale_bar(scene("100 nm"))
            self.assertEqual(result["bar_line"], [[300, 333], [500, 333]])
            self.assertNotIn("pixel_size_nm", result)
            self.assertNotIn("value", result)

    def test_caps_use_center_spacing_when_ocr_is_unavailable(self):
        image = scene("100 nm").copy()
        image[324:342, 300:304] = 255
        image[324:342, 496:500] = 255
        with patch.object(scalebar, "_ocr", return_value=None):
            result = scalebar.detect_scale_bar(image)
        self.assertEqual(result["bar_kind"], "capped")
        self.assertEqual(result["bar_line"], [[302, 333], [498, 333]])
        self.assertEqual(result["bar_px"], 196)
        self.assertNotIn("pixel_size_nm", result)


@unittest.skipUnless(os.environ.get("SCALEBAR_REAL_OCR") == "1", "set SCALEBAR_REAL_OCR=1")
class RealOCRTests(unittest.TestCase):
    def test_ticks_on_bright_texture_with_one_pixel_raster_jitter(self):
        result = scalebar.detect_scale_bar(tick_scene())
        self.assertEqual(result["bar_kind"], "ticks")
        self.assertEqual(result["bar_line"], [[251.5, 335.5], [551.5, 335.5]])
        self.assertEqual(result["bar_px"], 300)
        self.assertAlmostEqual(result["pixel_size_nm"], 1000 / 300)

    def test_known_nanometer_label(self):
        result = scalebar.detect_scale_bar(scene("100 nm"))
        print("REAL_OCR", result, flush=True)
        self.assertEqual(result["bar_px"], 200)
        self.assertEqual(result["length_nm"], 100)
        self.assertEqual(result["pixel_size_nm"], 0.5)

    def test_unicode_micrometer_label(self):
        result = scalebar.detect_scale_bar(scene("2 µm"))
        print("REAL_OCR", result, flush=True)
        self.assertEqual(result["bar_px"], 200)
        self.assertEqual(result["length_nm"], 2000)
        self.assertEqual(result["pixel_size_nm"], 10)

    def test_no_text_does_not_fabricate_scale(self):
        result = scalebar.detect_scale_bar(scene())
        print("REAL_OCR_NO_TEXT", result, flush=True)
        self.assertTrue(result["found"])
        self.assertEqual(result["bar_px"], 200)
        self.assertNotIn("pixel_size_nm", result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
