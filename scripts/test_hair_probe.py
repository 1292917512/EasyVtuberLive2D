"""Small, reproducible PSD fixtures for the advisory probe (not a production gate)."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from p1_hair_probe import analyze, save_review
from psd_packager import PSDLayer, write_psd


BASE = (225, 185, 110, 255)
PEN = (60, 30, 55, 255)


def polygon(*coords):
    img = np.zeros((260, 300, 4), np.uint8)
    cv2.fillPoly(img, [np.array(coords, np.int32)], BASE)
    return img


def tip():
    img = polygon((80, 30), (220, 30), (208, 144), (141, 224), (158, 149))
    cv2.polylines(img, [np.array([(208, 144), (141, 224), (158, 149)])], False, PEN, 3)
    return img


def fork():
    return polygon((48, 47), (260, 47), (232, 240), (164, 185),
                   (157, 100), (145, 190), (96, 244))


class HairReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'fixture.psd'

    def scan(self, lower, upper, middle=(), *, scale=1, **kwargs):
        layers = [PSDLayer('侧发', lower), *middle, PSDLayer('前刘海', upper)]
        if scale != 1:
            for l in layers:
                l.rgba = cv2.resize(l.rgba, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        write_psd(str(self.path), layers)
        _, result = analyze(self.path, face_width=240*scale, **kwargs)
        return result['candidates']

    def test_tip_at_two_scales_and_both_orientations(self):
        for scale in (1, 3):
            for sign in (-1, 1):
                f = tip()[:, ::sign]
                b = np.roll(f, 1, axis=1)
                hits = self.scan(b, f, scale=scale)
                self.assertTrue(any(e['kind']=='contour' and e['newly_visible'] > 12
                                    and e['box'][3] >= scale*220 for e in hits))

    def test_flat_backing_despite_large_overlap(self):
        base = polygon((5, 5), (295, 5), (295, 255), (5, 255))
        self.assertEqual(self.scan(base, fork()), [])

    def test_opposite_edge_polarity(self):
        left = polygon((20, 45), (160, 55), (143, 215), (30, 211))
        right = polygon((158, 55), (280, 32), (280, 243), (141, 215))
        self.assertEqual(self.scan(left, right), [])

    def test_covered_lower_cannot_contribute(self):
        cover = polygon((0, 0), (299, 0), (299, 259), (0, 259))
        self.assertEqual(self.scan(tip(), tip(), [PSDLayer('opaque', cover)]), [])

    def test_single_layer_double_lines_and_hidden_copy(self):
        f = tip()
        for x in (112, 123):
            cv2.line(f, (x, 60), (x+23, 104), PEN, 3)
        b = polygon((10, 3), (286, 3), (286, 250), (10, 250))
        self.assertEqual(self.scan(b, f, [PSDLayer('hidden_hair', f, visible=False)]), [])

    def test_rgb_line_without_matching_matte(self):
        b = polygon((2, 2), (298, 2), (298, 252), (2, 252))
        f = polygon((88, 86), (215, 86), (215, 191), (88, 191))
        for layer in (b, f):
            cv2.line(layer, (118, 94), (186, 94), PEN, 3)
        self.assertIn('ink', [e['kind'] for e in self.scan(b, f, shift=14)])

    def test_fragment_chain(self):
        b = polygon((29, 15), (53, 17), (41, 62))
        b[40:118:2, 124] = PEN
        f = polygon((125, 27), (207, 41), (201, 205), (125, 202))
        self.assertIn('fragments', [e['kind'] for e in self.scan(b, f)])

    def test_gap_static_and_motion_only(self):
        b = polygon((173, 65), (205, 65), (157, 138))
        self.assertIn('notch', [e['kind'] for e in self.scan(b, fork())])
        moved = np.roll(b, 8, axis=1)
        hits = self.scan(moved, fork(), shift=12)
        self.assertNotIn('notch', [e['kind'] for e in hits])
        self.assertTrue(any(e['kind']=='notch_shift' and e['visible_rest']==0 for e in hits))

    def test_custom_names_and_read_only_report(self):
        write_psd(str(self.path), [PSDLayer('alpha', tip()), PSDLayer('beta', tip())])
        before = hashlib.sha256(self.path.read_bytes()).digest()
        _, report = analyze(self.path)
        self.assertTrue(report['warnings'])
        layers, report = analyze(self.path, pattern='alpha|beta')
        out = self.path.parent/'review'
        save_review(layers, report, out)
        parsed = json.loads((out/'report.json').read_text(encoding='utf-8'))
        self.assertTrue(parsed['review'])
        self.assertTrue((out/'review.png').exists())
        self.assertEqual(before, hashlib.sha256(self.path.read_bytes()).digest())


if __name__ == '__main__':
    unittest.main()
