"""Automated capture tests. Run: python test_capture.py (no webcam required)."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import capture


def decode_video(path):
    reader = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            frames.append(frame)
        return frames
    finally:
        reader.release()


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.addCleanup(capture.release_capture)
        self.frame = np.full((120, 160, 3), (20, 70, 180), np.uint8)

    def start(self, frame=None, fps=10):
        path = capture.start_recording(self.frame if frame is None else frame,
                                       fps, self.root / 'videos')
        self.assertIsNotNone(path, 'No working video codec available')
        return path

    def test_photo_exact_pixels_and_unique_paths(self):
        target = self.root / 'photos'
        first = capture.save_photo(self.frame, target)
        second = capture.save_photo(self.frame, target)
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertNotEqual(first, second)
        np.testing.assert_array_equal(cv2.imread(str(first)), self.frame)
        self.assertTrue(second.is_file())

    def test_invalid_images_and_unwritable_path(self):
        for frame in (None, np.empty((0, 0, 3)), np.zeros((5, 5, 2), np.uint8),
                      np.zeros((5, 5), np.float32)):
            self.assertIsNone(capture.save_photo(frame, self.root))
            self.assertIsNone(capture.start_recording(frame, output_dir=self.root))
        blocked = self.root / 'file'
        blocked.touch()
        self.assertIsNone(capture.save_photo(self.frame, blocked))
        self.assertIsNone(capture.start_recording(self.frame, output_dir=blocked))
        self.assertFalse(capture.is_recording())

    def test_video_playback_and_effect_changes(self):
        path = self.start()
        for i in range(12):
            frame = self.frame if i < 6 else 255 - self.frame
            self.assertTrue(capture.record_frame(frame))
        self.assertEqual(capture.stop_recording(), path)
        frames = decode_video(path)
        self.assertEqual(len(frames), 12)
        self.assertEqual(frames[0].shape, self.frame.shape)
        self.assertLess(np.abs(frames[0].astype(float) - self.frame).mean(), 12)
        self.assertLess(np.abs(frames[-1].astype(float) - (255-self.frame)).mean(), 12)
        self.assertFalse(capture.is_recording())

    def test_toggle_cleanup_and_repeat(self):
        first = capture.toggle_recording(self.frame, 10, self.root)
        self.assertTrue(capture.is_recording())
        self.assertTrue(capture.record_frame(self.frame))
        self.assertIsNone(capture.start_recording(self.frame, 10, self.root))
        self.assertEqual(capture.toggle_recording(), first)
        second = self.start()
        self.assertNotEqual(first, second)
        self.assertTrue(capture.record_frame(self.frame))
        self.assertEqual(capture.release_capture(), second)
        self.assertIsNone(capture.release_capture())
        self.assertEqual(len(decode_video(second)), 1)

    def test_invalid_frames_and_indicator_do_not_modify_source(self):
        self.start()
        original = self.frame.copy()
        self.assertFalse(capture.record_frame(None))
        self.assertFalse(capture.record_frame(self.frame[:60]))
        display = capture.draw_recording_indicator(self.frame)
        np.testing.assert_array_equal(original, self.frame)
        self.assertFalse(np.array_equal(display, original))
        self.assertGreaterEqual(capture.get_recording_duration(), 0)
        self.assertTrue(capture.record_frame(self.frame))
        self.assertIsNotNone(capture.stop_recording())
        self.assertEqual(capture.get_recording_duration(), 0)
        self.assertFalse(capture.record_frame(self.frame))

    def test_grayscale_odd_size_and_fps_fallback(self):
        gray = np.full((121, 161), 128, np.uint8)
        path = self.start(gray, float('nan'))
        self.assertTrue(capture.record_frame(gray))
        self.assertEqual(capture.stop_recording(), path)
        frames = decode_video(path)
        self.assertEqual(frames[0].shape, (122, 162, 3))
        reader = cv2.VideoCapture(str(path))
        try:
            self.assertAlmostEqual(reader.get(cv2.CAP_PROP_FPS), capture.DEFAULT_FPS, delta=0.1)
        finally:
            reader.release()

    def test_empty_recording(self):
        path = self.start()
        self.assertIsNone(capture.stop_recording())
        self.assertFalse(path.exists())
        self.assertFalse(capture.is_recording())

    def test_codec_fallback(self):
        with patch.object(capture, 'VIDEO_FORMATS', (('ZZZZ', '.mp4'), ('MJPG', '.avi'))):
            path = self.start()
            self.assertEqual(path.suffix, '.avi')
            self.assertTrue(capture.record_frame(self.frame))
            self.assertEqual(capture.stop_recording(), path)
            self.assertEqual(len(decode_video(path)), 1)

    def test_all_codecs_fail(self):
        with patch.object(capture, 'VIDEO_FORMATS', (('ZZZZ', '.mp4'),)):
            self.assertIsNone(capture.start_recording(self.frame, 10, self.root))
            self.assertFalse(capture.is_recording())
            self.assertEqual(list(self.root.iterdir()), [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
