import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest
from unittest.mock import patch
from PySide6.QtCore import QSize
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QImage, QColor
from PySide6.QtMultimedia import QVideoFrame
from app import Window, frame_to_bgr


class Format:
    def __init__(self, w, h):
        self.size = QSize(w, h)

    def resolution(self):
        return self.size

    def maxFrameRate(self):
        return 30


class Device:
    def __init__(self, uid, name, formats, default=False):
        self.uid, self.name, self.formats, self.default = uid, name, formats, default

    def id(self):
        return self.uid

    def description(self):
        return self.name

    def videoFormats(self):
        return self.formats

    def isDefault(self):
        return self.default


class CameraUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_device_names_and_resolution_selection(self):
        one = Device("a", "USB Camera", [Format(1920, 1080), Format(1280, 720)], True)
        two = Device("b", "4K Webcam", [Format(3840, 2160)])
        with patch("app.QMediaDevices.videoInputs", return_value=[one, two]):
            win = Window()
            try:
                self.assertEqual(win.device_combo.currentText(), "USB Camera")
                self.assertEqual(win.resolution.currentText(), "1920 × 1080")
                win.device_combo.setCurrentIndex(1)
                self.assertEqual(win.device_combo.currentText(), "4K Webcam")
                self.assertEqual(win.resolution.currentText(), "3840 × 2160")
                self.assertEqual(win.resolution.count(), 1)
                win.refresh_devices()
                self.assertEqual(win.device_combo.currentText(), "4K Webcam")
            finally:
                win.close()

    def test_no_devices(self):
        with patch("app.QMediaDevices.videoInputs", return_value=[]):
            win = Window()
            try:
                self.assertEqual(win.device_combo.currentText(), "Камеры не найдены")
                self.assertFalse(win.start_button.isEnabled())
                self.assertTrue(win.open_button.isEnabled())
                self.assertTrue(win.refresh_button.isEnabled())
            finally:
                win.close()

    def test_frame_conversion_with_padding(self):
        image = QImage(7, 3, QImage.Format.Format_RGB888)
        image.fill(QColor(21, 62, 143))
        frame = frame_to_bgr(QVideoFrame(image))
        self.assertEqual(frame.shape, (3, 7, 3))
        self.assertEqual(frame[0, 0].tolist(), [143, 62, 21])


if __name__ == "__main__":
    unittest.main()
