import io
import os
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import test_api
from autosem.engine.instrument_marks import printed_rulers, suppress_instrument_marks
from autosem.engine.scalebar import detect_scale_bar


def scene(ticks=True):
    rgb = np.full((320, 1024, 3), 80, dtype=np.uint8)
    labels = np.zeros(rgb.shape[:2], dtype=np.uint32)
    if ticks:
        for i in range(6):
            x = 560 + 40 * i
            rgb[264:276, x:x + 4] = 255
            labels[264:276, x:x + 4] = i + 1
    else:
        rgb[264:268, 560:764] = 255
        labels[264:268, 560:764] = 1
    # Hollow printed glyphs with filled model masks, including a second instrument field.
    for i, x in enumerate([34, 48, 710, 724, 738]):
        rgb[284:300, x:x + 10] = 255
        rgb[286:298, x + 2:x + 8] = 80
        labels[284:300, x:x + 10] = 10 + i
    rgb[270:278, 578:594] = 248
    labels[270:278, 578:594] = 70001
    rgb[120:136, 80:100] = 130
    labels[120:136, 80:100] = 70002
    return rgb, labels


def marked_ids(rgb, labels):
    return suppress_instrument_marks(rgb, labels)[1]


def inset_panel(frame=False, inverted=False, colored=False):
    rng = np.random.default_rng(38)
    canvas = Image.fromarray(rng.integers(40, 175, (512, 768), dtype=np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 404, 767, 480), fill=(250, 250, 250), outline=(20, 20, 20))
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    text_ink = (250, 22, 22) if colored else (22, 22, 22)
    bar_ink = (22, 250, 22) if colored else (22, 22, 22)
    draw.text((358, 410), "200nm", fill=text_ink, font=font, anchor="ma")
    draw.text((55, 440), "WD = 5 mm", fill=text_ink, font=font)
    for x in (335, 380):
        draw.rectangle((x, 437, x + 2, 461), fill=bar_ink)
    if frame:
        draw.rectangle((335, 437, 382, 461), outline=bar_ink, width=2)
    else:
        draw.rectangle((335, 448, 382, 450), fill=bar_ink)
    buf = io.BytesIO()
    (ImageOps.invert(canvas) if inverted else canvas).save(buf, format="JPEG", quality=58)
    return np.asarray(Image.open(buf).convert("RGB"))


class InstrumentMarkTests(unittest.TestCase):
    def test_inset_panel_clears_all_instrument_text_and_preserves_both_specimen_regions(self):
        for inverted in (False, True):
            rgb = inset_panel(inverted=inverted)
            ruler, = [r for r in printed_rulers(rgb) if r.label_box]
            self.assertEqual((ruler.kind, ruler.panel_rows), ("capped", (405, 480)))
            np.testing.assert_allclose(ruler.endpoints, (336.5, 381.5), atol=0.5)
            labels = np.zeros(rgb.shape[:2], dtype=np.uint32)
            labels[416:425, 343:350] = 1       # scale text
            labels[449:454, 73:84] = 2         # separate instrument field
            labels[395:410, 115:128] = 3       # crosses the upper boundary
            labels[476:493, 215:228] = 4       # crosses the lower boundary
            labels[490:505, 48:62] = 5
            cleaned, excluded = suppress_instrument_marks(rgb, labels)
            self.assertEqual(excluded, {1, 2})
            filtered = np.where(np.isin(cleaned, list(excluded)), 0, cleaned)
            expected = labels.copy()
            expected[405:480] = 0
            np.testing.assert_array_equal(filtered, expected)

    def test_short_frame_near_text_does_not_mask_the_panel(self):
        rgb = inset_panel(frame=True)
        self.assertFalse([r for r in printed_rulers(rgb) if r.label_box])

    @unittest.skipUnless(os.environ.get("SCALEBAR_REAL_OCR") == "1", "set SCALEBAR_REAL_OCR=1")
    def test_read_short_capped_ruler_in_a_compressed_inset_panel(self):
        for colored in (False, True):
            with self.subTest(colored=colored):
                result = detect_scale_bar(inset_panel(colored=colored))
                self.assertEqual((result["bar_kind"], result["length_nm"]), ("capped", 200))
                self.assertAlmostEqual(result["bar_px"], 45, delta=0.5)
                self.assertAlmostEqual(result["pixel_size_nm"], 200 / result["bar_px"])

    def test_capped_bar_and_faint_text_in_separate_footer(self):
        rng = np.random.default_rng(21)
        image = rng.integers(55, 105, size=(320, 512), dtype=np.uint8)
        image[265:] = 7
        image[278:281, 340:441] = 255
        for x in (340, 438):
            image[274:285, x:x + 3] = 255
        for x in (416, 425, 434):
            image[291:301, x:x + 6] = 165
            image[293:299, x + 2:x + 4] = 7
        labels = np.zeros(image.shape, dtype=np.uint32)
        labels[291:301, 416:422] = 10
        labels[292:300, 40:50] = 11
        labels[255:268, 48:68] = 70000
        for gray in (image, 255 - image):
            rgb = np.repeat(gray[..., None], 3, axis=2)
            ruler, = [r for r in printed_rulers(rgb) if r.label_box]
            self.assertEqual((ruler.kind, ruler.panel_rows, ruler.endpoints), ("capped", (265, 320), (341.5, 439.5)))
            cleaned, excluded = suppress_instrument_marks(rgb, labels)
            self.assertEqual(excluded, {10, 11})
            self.assertFalse(np.any(cleaned[265:] == 70000))
            np.testing.assert_array_equal(cleaned[:265], labels[:265])

    def test_mixed_particle_keeps_its_id_and_only_loses_printed_pixels(self):
        rgb, labels = scene()
        labels[244:276, 548:572] = 1
        raw = labels.copy()
        cleaned, excluded = suppress_instrument_marks(rgb, labels)
        self.assertNotIn(1, excluded)
        expected = raw.copy()
        expected[264:276, 560:564] = 0
        np.testing.assert_array_equal(cleaned, expected)
        np.testing.assert_array_equal(raw, labels)

    def test_rulers_and_text_but_not_the_particle_between_ticks(self):
        for ticks in (True, False):
            rgb, labels = scene(ticks)
            expected = (set(range(1, 7)) if ticks else {1}) | set(range(10, 15))
            for image, mask in ((rgb, labels), (255 - rgb[::-1], labels[::-1])):
                self.assertEqual(marked_ids(image, mask), expected)

    def test_unlabelled_rods_and_incidental_contact_are_retained(self):
        for ticks in (True, False):
            rgb, labels = scene(ticks)
            rgb[284:300] = 80
            self.assertFalse(marked_ids(rgb, labels))
        rgb, labels = scene()
        labels[244:264, 548:572] = 1
        self.assertNotIn(1, marked_ids(rgb, labels))


class InstrumentMarkAPITests(unittest.TestCase):
    setUp = test_api.APITests.setUp
    submit = test_api.APITests.submit
    done = test_api.APITests.done

    def test_uncalibrated_resized_crop_and_review_use_original_instance_ids(self):
        rgb, labels = scene()
        data = io.BytesIO()
        Image.fromarray(rgb).save(data, format="PNG")
        uploaded = self.client.post("/api/images", files={"file": ("ticks.png", data.getvalue(), "image/png")})
        image_id = uploaded.json()["image_id"]
        self.engine.predict = lambda img, params: (labels[:2 * img.shape[0]:2, ::2], {"inference_seconds": 0.001})
        result = self.done(image_id, max_side=512, content_height=274)["result"]
        self.assertEqual((result["count"], result["raw_count"], result["unit"]), (2, 8, "px"))
        self.assertEqual(sum(result["histogram"]["counts"]), 2)
        excluded = {row["instance_id"] for row in result["instances"] if row["instrument_annotation"]}
        self.assertEqual(excluded, set(range(1, 7)))
        mask_url = result["downloads"]["labels.npy"]
        filtered = np.load(io.BytesIO(self.client.get(mask_url).content))
        expected = np.where(np.isin(labels, [70001, 70002]), labels, 0)
        expected[274:] = 0
        np.testing.assert_array_equal(filtered, expected)
        self.assertAlmostEqual(result["coverage"], np.count_nonzero(expected) / (1024 * 274))
        restored = self.client.post(f'/api/runs/{result["run_id"]}/exclude', json={"instance_ids": sorted(excluded - {1})})
        self.assertEqual(restored.json()["result"]["count"], 3)
        restored_labels = np.load(io.BytesIO(self.client.get(mask_url).content))
        expected[:274][labels[:274] == 1] = 1
        np.testing.assert_array_equal(restored_labels, expected)
