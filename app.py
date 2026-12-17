"""Cam Counter desktop application."""
import sys
import time
from pathlib import Path
import cv2 as cv
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal, QRect
from PySide6.QtGui import QImage, QPainter, QColor
from PySide6.QtMultimedia import QCamera, QMediaCaptureSession, QMediaDevices, QVideoSink, QVideoFrame
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,
    QLabel,QPushButton,QComboBox,QSpinBox,QCheckBox,QFileDialog,QMessageBox,QInputDialog,
    QGroupBox,QFormLayout,QPlainTextEdit,QSplitter)
from counter import analyze, render, central_roi, draw_work_area


def frame_to_bgr(frame):
    """Convert the full camera frame, respecting QImage row padding."""
    if frame is None or not frame.isValid():
        return None
    image = frame.toImage().convertToFormat(QImage.Format.Format_RGB888)
    if image.isNull():
        return None
    rows = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
    rgb = rows[:, :image.width() * 3].reshape(image.height(), image.width(), 3)
    return cv.cvtColor(rgb, cv.COLOR_RGB2BGR)


class Camera:
    """Qt opens the exact selected device by its native identifier, not an OpenCV index."""
    def __init__(self, device, camera_format, parent):
        self.camera = QCamera(device, parent)
        self.session = QMediaCaptureSession(parent)
        self.sink = QVideoSink(parent)
        self.frame = None
        self.error = None
        self.started_at = time.monotonic()
        self.last_frame_at = self.started_at
        self.sink.videoFrameChanged.connect(self.receive)
        self.camera.errorOccurred.connect(self.on_error)
        self.session.setCamera(self.camera)
        self.session.setVideoSink(self.sink)
        if camera_format is not None:
            self.camera.setCameraFormat(camera_format)
        self.camera.start()

    def receive(self, frame):
        if frame.isValid():
            self.frame = frame
            self.last_frame_at = time.monotonic()

    def on_error(self, error, message):
        self.error = message or "Не удалось получить изображение с камеры."

    def latest(self):
        return frame_to_bgr(self.frame)

    def stop(self):
        self.camera.stop()
        self.session.setCamera(None)
        self.session.setVideoSink(None)
        self.sink.videoFrameChanged.disconnect(self.receive)
        self.camera.errorOccurred.disconnect(self.on_error)
        self.frame = None
        self.sink.deleteLater()
        self.session.deleteLater()
        self.camera.deleteLater()


class Canvas(QWidget):
    clicked = Signal(int,int,int)
    def __init__(self):
        super().__init__()
        self.setMinimumSize(420,300)
        self.image = None
        self.target = QRect()

    def show_frame(self,frame):
        rgb = cv.cvtColor(frame,cv.COLOR_BGR2RGB)
        h,w = rgb.shape[:2]
        self.image = QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy()
        self.update()

    def paintEvent(self,event):
        p = QPainter(self)
        p.fillRect(self.rect(),QColor("#1d232b"))
        if self.image is None:
            p.setPen(QColor("#c4ceda"))
            p.drawText(self.rect(),Qt.AlignmentFlag.AlignCenter,"Откройте фото или включите камеру")
            self.target = QRect()
            return
        size = self.image.size().scaled(self.size(),Qt.AspectRatioMode.KeepAspectRatio)
        self.target = QRect((self.width()-size.width())//2,(self.height()-size.height())//2,size.width(),size.height())
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.drawImage(self.target,self.image)

    def mousePressEvent(self,event):
        pt = event.position().toPoint()
        if self.image and self.target.contains(pt):
            x = int((pt.x()-self.target.x()) * self.image.width()/self.target.width())
            y = int((pt.y()-self.target.y()) * self.image.height()/self.target.height())
            self.clicked.emit(x,y,event.button().value)


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cam Counter")
        self.resize(1240,780)
        self.camera = None
        self.image = None
        self.result = None
        self.points = []
        self.canvas = Canvas()
        self.canvas.clicked.connect(self.click_region)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.preview)
        self.timer.start(80)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        top = QHBoxLayout()
        layout.addLayout(top)
        self.devices = QMediaDevices(self)
        self.device_combo = QComboBox()
        self.device_combo.setMinimumContentsLength(20)
        self.device_combo.setToolTip("Выберите физическую или виртуальную камеру по названию")
        self.resolution = QComboBox()
        self.refresh_button = QPushButton("Обновить")
        self.refresh_button.clicked.connect(self.refresh_devices)
        self.device_combo.currentIndexChanged.connect(self.refresh_formats)
        self.devices.videoInputsChanged.connect(self.devices_changed)
        top.addWidget(QLabel("Камера"))
        top.addWidget(self.device_combo, 1)
        top.addWidget(self.refresh_button)
        top.addWidget(self.resolution)
        self.start_button = QPushButton("Включить")
        self.start_button.clicked.connect(self.toggle_camera)
        top.addWidget(self.start_button)
        self.capture_button = QPushButton("Снимок и подсчёт")
        self.capture_button.clicked.connect(self.capture)
        top.addWidget(self.capture_button)
        self.open_button = QPushButton("Открыть фото…")
        self.open_button.clicked.connect(self.open_photo)
        top.addWidget(self.open_button)
        top.addStretch()
        split = QSplitter()
        layout.addWidget(split,1)
        split.addWidget(self.canvas)
        controls = QWidget()
        side = QVBoxLayout(controls)
        split.addWidget(controls)
        split.setSizes([950,290])
        self.total = QLabel("—")
        self.total.setStyleSheet("font-size: 46px; font-weight: 700; color: #278a62;")
        side.addWidget(QLabel("Количество предметов"))
        side.addWidget(self.total)
        self.status = QLabel("Нет изображения")
        self.status.setWordWrap(True)
        side.addWidget(self.status)
        settings = QGroupBox("Выделение предметов")
        form = QFormLayout(settings)
        self.roi_percent = QSpinBox()
        self.roi_percent.setRange(10,100)
        self.roi_percent.setValue(70)
        self.roi_percent.setSingleStep(5)
        self.roi_percent.setSuffix(" %")
        self.roi_percent.setKeyboardTracking(False)
        self.roi_percent.setToolTip("Считать только внутри центральной рамки; 100% — весь кадр")
        self.roi_percent.valueChanged.connect(self.work_area_changed)
        form.addRow("Рабочая область",self.roi_percent)
        self.threshold = QSpinBox()
        self.threshold.setRange(0,255)
        self.threshold.setSpecialValueText("Автоматически")
        form.addRow("Порог фона",self.threshold)
        self.min_area = QSpinBox()
        self.min_area.setRange(1,10000000)
        self.min_area.setValue(30)
        form.addRow("Мин. площадь, px²",self.min_area)
        self.mask = QCheckBox("Показать маску")
        self.mask.toggled.connect(self.redraw)
        form.addRow(self.mask)
        side.addWidget(settings)
        self.recount = QPushButton("Пересчитать")
        self.recount.clicked.connect(self.process)
        side.addWidget(self.recount)
        self.reset = QPushButton("Автоматический эталон")
        self.reset.clicked.connect(self.reset_reference)
        side.addWidget(self.reset)
        hint = QLabel("ЛКМ по отдельно лежащему предмету — добавить или убрать эталон (в том числе вид сбоку). ПКМ по группе — исправить число. Синий — эталон, жёлтый — нужна проверка.")
        hint.setWordWrap(True)
        side.addWidget(hint)
        self.notes = QPlainTextEdit()
        self.notes.setReadOnly(True)
        side.addWidget(self.notes,1)
        self.copy = QPushButton("Копировать количество")
        self.copy.clicked.connect(self.copy_count)
        side.addWidget(self.copy)
        self.save = QPushButton("Сохранить результат…")
        self.save.clicked.connect(self.save_result)
        side.addWidget(self.save)
        self.refresh_devices()

    def refresh_devices(self):
        if self.camera is not None:
            return
        previous = self.device_combo.currentData()
        previous_id = previous.id() if previous is not None else None
        devices = QMediaDevices.videoInputs()
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        selected = -1
        names = {}
        for device in devices:
            name = device.description() or "Камера"
            names[name] = names.get(name, 0) + 1
        used = {}
        for i, device in enumerate(devices):
            name = device.description() or "Камера"
            used[name] = used.get(name, 0) + 1
            label = f"{name} ({used[name]})" if names[name] > 1 else name
            self.device_combo.addItem(label, device)
            if device.id() == previous_id:
                selected = i
        if not devices:
            self.device_combo.addItem("Камеры не найдены", None)
        else:
            if selected < 0:
                selected = next((i for i, d in enumerate(devices) if d.isDefault()), 0)
            self.device_combo.setCurrentIndex(selected)
        self.device_combo.blockSignals(False)
        self.refresh_formats()
        self.update_buttons()

    def devices_changed(self):
        if self.camera is not None:
            selected = self.device_combo.currentData()
            if selected is not None and not any(d.id() == selected.id() for d in QMediaDevices.videoInputs()):
                self.stop_camera()
                self.status.setText("Камера отключена.")
        self.refresh_devices()

    def refresh_formats(self, *_):
        previous = self.resolution.currentText()
        self.resolution.clear()
        device = self.device_combo.currentData()
        if device is None:
            return
        formats = {}
        for fmt in device.videoFormats():
            size = fmt.resolution()
            key = (size.width(), size.height())
            if min(key) <= 0:
                continue
            if key not in formats or fmt.maxFrameRate() > formats[key].maxFrameRate():
                formats[key] = fmt
        if not formats:
            self.resolution.addItem("Автоматически", None)
            return
        for w, h in sorted(formats, key=lambda k: k[0]*k[1], reverse=True):
            self.resolution.addItem(f"{w} × {h}", formats[w,h])
        i = self.resolution.findText(previous) if previous else -1
        if i < 0:
            i = self.resolution.findText("1920 × 1080")
        self.resolution.setCurrentIndex(max(0, i))

    def update_buttons(self):
        live = self.camera is not None
        ready = self.image is not None and not live
        self.capture_button.setEnabled(live)
        available = self.device_combo.currentData() is not None
        self.device_combo.setEnabled(not live and available)
        self.refresh_button.setEnabled(not live)
        self.resolution.setEnabled(not live and available)
        self.start_button.setEnabled(live or available)
        self.start_button.setText("Остановить" if live else "Включить")
        self.recount.setEnabled(ready)
        self.reset.setEnabled(ready)
        self.copy.setEnabled(ready and self.result is not None)
        self.save.setEnabled(ready and self.result is not None)

    def stop_camera(self):
        if self.camera:
            self.camera.stop()
            self.camera = None
        self.update_buttons()

    def toggle_camera(self):
        if self.camera:
            self.capture()
            return
        device = self.device_combo.currentData()
        if device is None:
            return
        self.image = self.result = None
        self.points = []
        try:
            self.camera = Camera(device, self.resolution.currentData(), self)
        except Exception as exc:
            self.status.setText(f"Ошибка открытия камеры: {exc}")
            self.update_buttons()
            return
        self.total.setText("—")
        self.notes.clear()
        self.status.setText("Открытие камеры…")
        self.update_buttons()

    def preview(self):
        if not self.camera:
            return
        if self.camera.error:
            self.status.setText(self.camera.error)
            self.stop_camera()
            return
        if time.monotonic() - self.camera.last_frame_at > 10:
            self.stop_camera()
            self.status.setText("Камера не выдаёт кадры. Проверьте подключение и разрешения Windows.")
            return
        frame = self.camera.latest()
        if frame is not None:
            h,w = frame.shape[:2]
            scale = min(1.,1280/max(w,h))
            preview = cv.resize(frame,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA) if scale < 1 else frame
            preview = draw_work_area(preview.copy(),central_roi(preview.shape,self.roi_percent.value()))
            self.canvas.show_frame(preview)
            self.status.setText(f"Фактический кадр: {w} × {h}")

    def capture(self):
        if not self.camera:
            return
        frame = self.camera.latest()
        if frame is None:
            self.stop_camera()
            self.status.setText("Кадр ещё не получен.")
            return
        self.stop_camera()
        self.set_image(frame.copy())

    def open_photo(self):
        path,_ = QFileDialog.getOpenFileName(self,"Открыть фотографию","","Изображения (*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff);;Все файлы (*)")
        if not path:
            return
        try:
            image = cv.imdecode(np.fromfile(path,dtype=np.uint8),cv.IMREAD_COLOR)
            if image is None:
                raise ValueError("Неподдерживаемое или повреждённое изображение")
        except Exception as exc:
            QMessageBox.warning(self,"Ошибка",str(exc))
            return
        self.stop_camera()
        self.set_image(image)

    def set_image(self,image):
        self.image = image
        self.points = []
        self.process()

    def work_area_changed(self,*_):
        if self.image is not None and not self.camera:
            self.process()

    def process(self):
        if self.image is None or self.camera:
            return
        try:
            self.result = analyze(self.image,self.threshold.value(),self.min_area.value(),self.points,self.roi_percent.value())
        except Exception as exc:
            self.result = None
            self.status.setText(f"Ошибка подсчёта: {exc}")
            self.total.setText("—")
            self.canvas.show_frame(self.image)
            self.update_buttons()
            return
        self.redraw()
        self.update_buttons()

    def reset_reference(self):
        self.points = []
        self.process()

    def click_region(self,x,y,button):
        if self.camera or not self.result:
            return
        r = self.result.region_at(x,y)
        if not r:
            return
        if button == Qt.MouseButton.LeftButton.value:
            if r.touches_border:
                return
            if not self.points:
                self.points = [(x,y)]
            else:
                index = next((i for i,p in enumerate(self.points) if self.result.region_at(*p) is r),None)
                if index is None:
                    self.points.append((x,y))
                else:
                    self.points.pop(index)
            self.process()
        elif button == Qt.MouseButton.RightButton.value:
            value,ok = QInputDialog.getInt(self,"Коррекция","Число предметов в выделенной области:",r.count,0,1000000)
            if ok:
                r.count,r.uncertain,r.reason = value,False,"Исправлено вручную"
                self.redraw()

    def redraw(self,*_):
        if self.camera or self.image is None or self.result is None:
            return
        r = self.result
        self.canvas.show_frame(render(self.image,r,self.mask.isChecked()))
        self.total.setText((f"≈ {r.total} шт." if r.uncertain else f"{r.total} шт.") if r.has_estimate else "—")
        self.status.setText(f"{len(r.regions)} областей · {r.uncertain} требуют проверки · порог {r.threshold:.0f}")
        self.notes.setPlainText("\n\n".join(r.warnings + [f"{i}: {a.count} шт. — {a.reason}" for i,a in enumerate(r.regions,1) if a.uncertain]))
        self.update_buttons()

    def copy_count(self):
        if self.result and self.result.has_estimate:
            QApplication.clipboard().setText(str(self.result.total))

    def save_result(self):
        if self.image is None or not self.result:
            return
        path,_ = QFileDialog.getSaveFileName(self,"Сохранить размеченное фото","count.png","PNG (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        try:
            ok,data = cv.imencode(".png",render(self.image,self.result))
            if not ok:
                raise ValueError("Ошибка кодирования PNG")
            Path(path).write_bytes(data.tobytes())
        except Exception as exc:
            QMessageBox.warning(self,"Ошибка",str(exc))

    def closeEvent(self,event):
        self.stop_camera()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Cam Counter")
    window = Window()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
