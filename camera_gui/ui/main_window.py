"""Main application window.

Wires the control panel to the backend and the capture/recorder threads, and
runs the live display. The display is driven by a QTimer at ``cfg.display_fps``
that polls the ring buffer for the newest frame — the capture thread keeps
running at full rate underneath, so the preview is decimated, not throttling.
"""
from __future__ import annotations

import time

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QStatusBar,
    QWidget,
)

from ..backends.base import CameraBackend
from ..config import AppConfig, TriggerMode
from ..core import CaptureThread, RingBuffer, Recorder
from ..core.antialias import gaussian_blur
from ..core.recorder import RecordFormat
from .controls import ControlPanel


class MainWindow(QMainWindow):
    def __init__(self, cfg: AppConfig, backend: CameraBackend):
        super().__init__()
        self.cfg = cfg
        self.backend = backend

        self.ring = RingBuffer(cfg.ring_size)
        self.recorder = Recorder(cfg.record_dir)
        self.capture = CaptureThread(backend, self.ring, self.recorder)

        self._levels_set = False
        self._disp_t0 = time.perf_counter()
        self._disp_count = 0
        self._disp_fps = 0.0
        self._last_index = -1
        self._last_shape = None

        self.setWindowTitle(f"VC Camera — {cfg.backend} ({cfg.device})")
        self.resize(1100, 600)
        self._build_ui()

        self.backend.open()

        # Display timer.
        self._timer = QTimer(self)
        self._timer.setInterval(int(1000 / max(cfg.display_fps, 1)))
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    # --- UI construction ---------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)

        # Live image view (pyqtgraph). ImageView gives us a histogram + level
        # sliders for contrast control out of the box.
        pg.setConfigOptions(imageAxisOrder="row-major")
        self.view = pg.ImageView()
        self.view.ui.roiBtn.hide()
        self.view.ui.menuBtn.hide()
        # When the frame is larger than the widget, pyqtgraph would otherwise
        # draw it nearest-neighbour, which aliases periodic targets (LED
        # arrays) into moire. autoDownsample area-averages to screen size.
        self.view.getImageItem().setAutoDownsample(True)
        self._aa_sigma = float(self.cfg.preview_aa_sigma)
        layout.addWidget(self.view, stretch=1)

        # Grid overlay: one line item (connect="pairs") in image-pixel
        # coordinates, plus a red centre cross. Rebuilt only when the frame
        # size or spacing changes.
        vb = self.view.getView()
        self._grid_on = bool(self.cfg.grid)
        self._grid_spacing = int(self.cfg.grid_spacing)
        self._grid_key = None
        self._grid_item = pg.PlotCurveItem(
            pen=pg.mkPen((0, 255, 0, 170), width=1, cosmetic=True), connect="pairs")
        self._cross_item = pg.PlotCurveItem(
            pen=pg.mkPen((255, 60, 60, 200), width=1, cosmetic=True), connect="pairs")
        for it in (self._grid_item, self._cross_item):
            it.setZValue(10)
            vb.addItem(it, ignoreBounds=True)
            it.setVisible(self._grid_on)

        # ROI picker state (see _set_pick_mode).
        self._picking = False
        self._pick_item = None       # draggable RectROI
        self._actual_item = None     # where the camera will really put it
        self._pick_guard = False

        self.controls = ControlPanel(self.cfg)
        self.controls.setFixedWidth(300)
        layout.addWidget(self.controls)

        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())
        self._status = QLabel("Idle")
        self.statusBar().addWidget(self._status)

        self._connect()

    def _connect(self) -> None:
        c = self.controls
        c.streamToggled.connect(self._set_streaming)
        c.exposureChanged.connect(self.backend.set_exposure)
        c.gainChanged.connect(self.backend.set_gain)
        c.fpsChanged.connect(self.backend.set_fps)
        c.binningChanged.connect(self._set_binning)
        c.roiApplied.connect(self._set_roi)
        c.triggerModeChanged.connect(self.backend.set_trigger_mode)
        c.flashToggled.connect(self.backend.set_flash)
        c.softwareTrigger.connect(self.backend.software_trigger)
        c.recordToggled.connect(self._set_recording)
        c.autoLevelsRequested.connect(self._auto_levels)
        c.antialiasChanged.connect(self._set_aa_sigma)
        c.roiPickToggled.connect(self._set_pick_mode)
        c.gridChanged.connect(self._set_grid)

    # --- control handlers --------------------------------------------------
    def _set_streaming(self, on: bool) -> None:
        if on:
            self.capture.start()
        else:
            self.capture.stop()

    def _set_binning(self, factor: int) -> None:
        self._with_capture_paused(lambda: self.backend.set_binning(factor))
        self._levels_set = False

    def _set_roi(self, x: int, y: int, w: int, h: int) -> None:
        self._with_capture_paused(lambda: self.backend.set_roi(x, y, w, h))
        self._levels_set = False
        self._status.setText(f"ROI {w}x{h} at ({x}, {y})")
        if (x or y) and not self.backend.roi_offset_supported:
            self._status.setText(
                "X/Y ignored: this camera driver can't move the ROI yet, "
                "so it sits at the sensor's top-left corner")

    # --- grid --------------------------------------------------------------
    def _set_grid(self, on: bool, spacing: int) -> None:
        self._grid_on, self._grid_spacing = bool(on), max(int(spacing), 1)
        self._grid_key = None
        for it in (self._grid_item, self._cross_item):
            it.setVisible(self._grid_on)
        frame = self.ring.latest()
        if frame is not None:
            self._update_grid(frame.data.shape)

    def _update_grid(self, shape) -> None:
        if not self._grid_on:
            return
        h, w = int(shape[0]), int(shape[1])
        key = (h, w, self._grid_spacing)
        if key == self._grid_key:
            return
        self._grid_key = key
        s = self._grid_spacing
        xs, ys = [], []
        for x in range(0, w + 1, s):                 # vertical lines
            xs += [x, x]; ys += [0, h]
        for y in range(0, h + 1, s):                 # horizontal lines
            xs += [0, w]; ys += [y, y]
        self._grid_item.setData(np.array(xs, float), np.array(ys, float))
        cx, cy = w / 2.0, h / 2.0
        self._cross_item.setData(np.array([cx, cx, 0, w], float),
                                 np.array([0, h, cy, cy], float))

    # --- ROI picker --------------------------------------------------------
    def _full_frame(self) -> tuple[int, int]:
        fw, fh = self.cfg.width_range[1], self.cfg.height_range[1]
        if self.cfg.camera.binning > 1:
            fw, fh = fw // 2, fh // 2 // 8 * 8      # 1232 x 1032
        return fw, fh

    def _snap_roi(self, x: float, y: float, w: float, h: float):
        """Round to sizes the sensor accepts and keep the box on the frame."""
        fw, fh = self._full_frame()
        wmin, _, wstep = self.cfg.width_range
        hmin, _, hstep = self.cfg.height_range
        w = int(min(max(round(w / wstep) * wstep, wmin), fw // wstep * wstep))
        h = int(min(max(round(h / hstep) * hstep, hmin), fh // hstep * hstep))
        x = int(min(max(round(x / 8) * 8, 0), (fw - w) // 8 * 8))
        # Measured: the sensor moves the window in 8-row steps (1500 -> 1496).
        y = int(min(max(round(y / 8) * 8, 0), (fh - h) // 8 * 8))
        return x, y, w, h

    def _set_pick_mode(self, on: bool) -> None:
        vb = self.view.getView()
        if on:
            self._picking = True
            x, y, w, h = self._snap_roi(*self.controls.roi_values())
            self.controls.set_roi_fields(x, y, w, h)
            fw, fh = self._full_frame()
            # Stream the whole sensor so the box can be placed on the scene.
            self._with_capture_paused(lambda: self.backend.set_roi(0, 0, fw, fh))
            self._levels_set = False
            self._pick_item = pg.RectROI(
                [x, y], [w, h], pen=pg.mkPen((255, 220, 0), width=2),
                maxBounds=QRectF(0, 0, fw, fh), removable=False)
            self._pick_item.addScaleHandle([0, 0], [1, 1])
            self._pick_item.setZValue(20)
            self._pick_item.sigRegionChanged.connect(self._on_pick_moved)
            self._pick_item.sigRegionChangeFinished.connect(self._on_pick_finished)
            vb.addItem(self._pick_item)
            if not self.backend.roi_offset_supported:
                # Dashed box: where the camera will actually put this ROI.
                self._actual_item = pg.PlotCurveItem(
                    pen=pg.mkPen((255, 255, 255, 180), width=1,
                                 style=Qt.DashLine, cosmetic=True))
                self._actual_item.setZValue(19)
                vb.addItem(self._actual_item, ignoreBounds=True)
            self._on_pick_moved()
            msg = "Drag/resize the yellow box, then click Apply ROI"
            if not self.backend.roi_offset_supported:
                msg += ("  (the driver can't move the ROI yet: the dashed box "
                        "is where it will really be)")
            if not self.capture.is_running:
                msg = "Start streaming to see the frame. " + msg
            self._status.setText(msg)
        else:
            if not self._picking:
                return
            self._picking = False
            for it in (self._pick_item, self._actual_item):
                if it is not None:
                    vb.removeItem(it)
            self._pick_item = self._actual_item = None
            self._set_roi(*self.controls.roi_values())

    def _on_pick_moved(self, *_) -> None:
        if self._pick_item is None:
            return
        pos, size = self._pick_item.pos(), self._pick_item.size()
        x, y, w, h = self._snap_roi(pos.x(), pos.y(), size.x(), size.y())
        self.controls.set_roi_fields(x, y, w, h)
        if self._actual_item is not None:
            self._actual_item.setData(np.array([0, w, w, 0, 0], float),
                                      np.array([0, 0, h, h, 0], float))

    def _on_pick_finished(self, *_) -> None:
        """Snap the box itself to the accepted values once the drag ends."""
        if self._pick_item is None or self._pick_guard:
            return
        x, y, w, h = self.controls.roi_values()
        self._pick_guard = True
        try:
            self._pick_item.setPos([x, y], update=False, finish=False)
            self._pick_item.setSize([w, h], finish=False)
        finally:
            self._pick_guard = False

    def _with_capture_paused(self, fn) -> None:
        """Apply a format-changing control safely around the capture loop."""
        was_running = self.capture.is_running
        if was_running:
            self.capture.stop()
        try:
            fn()
        except Exception as exc:  # show it instead of silently dying
            self._status.setText(f"Format change failed: {exc}")
        if was_running:
            try:
                self.capture.start()
            except Exception as exc:
                self._status.setText(f"Restart failed: {exc}")

    def _set_recording(self, on: bool, fmt: RecordFormat) -> None:
        if on:
            if not self.capture.is_running:
                # Recording without a stream is almost never intended.
                self.controls.set_recording_state(False)
                self._status.setText("Start streaming before recording")
                return
            cam = self.cfg.camera
            meta = {
                "backend": self.cfg.backend,
                "device": self.cfg.device,
                "pixel_format": self.cfg.pixel_format,
                "roi": cam.roi.as_tuple(),
                "binning": cam.binning,
                "exposure_us": cam.exposure_us,
                "gain": cam.gain,
                "trigger": cam.trigger.value,
            }
            # fps 0 means "sensor max": tag the file with the measured rate.
            fps = cam.fps if cam.fps > 0 else (self.capture.stats().capture_fps or 30.0)
            base = self.recorder.start(fmt, meta, fps=fps)
            self._status.setText(f"Recording → {base}")
        else:
            stats = self.recorder.stop()
            self._status.setText(
                f"Saved {stats.frames_written} frames "
                f"({stats.bytes_written / 1e6:.1f} MB) to {stats.path}"
            )

    def _set_aa_sigma(self, sigma: float) -> None:
        self._aa_sigma = float(sigma)
        self._last_index = -1          # redraw the current frame now

    def _auto_levels(self) -> None:
        frame = self.ring.latest()
        if frame is not None:
            lo, hi = np.percentile(frame.data, (1, 99))
            self.view.setLevels(float(lo), float(max(hi, lo + 1)))

    # --- display loop ------------------------------------------------------
    def _on_tick(self) -> None:
        frame = self.ring.latest()
        if frame is not None and frame.index != self._last_index:
            self._last_index = frame.index
            # transpose so row-major (H, W) shows upright with row-major order on.
            # imageAxisOrder is "row-major", so (H, W) displays upright as-is.
            img = frame.data
            # A new frame size (ROI / binning / pick mode) re-fits the view.
            # Keyed on the shape, not on the format change itself, because the
            # ring may still hold old-size frames for a tick or two.
            if img.shape != self._last_shape:
                self._last_shape = img.shape
                self._levels_set = False
            if self._aa_sigma > 0:
                # Preview-only low-pass; the ring buffer / RAW are untouched.
                img = gaussian_blur(img, self._aa_sigma)
            self.view.setImage(
                img,
                autoRange=not self._levels_set,
                autoLevels=not self._levels_set,
                autoHistogramRange=not self._levels_set,
            )
            self._levels_set = True
            self._disp_count += 1
            self._update_grid(img.shape)

        self._update_status()

    def _update_status(self) -> None:
        now = time.perf_counter()
        elapsed = now - self._disp_t0
        if elapsed >= 0.5:
            self._disp_fps = self._disp_count / elapsed
            self._disp_t0 = now
            self._disp_count = 0

        cs = self.capture.stats()
        rs = self.recorder.stats()
        parts = [
            f"capture {cs.capture_fps:6.1f} fps",
            f"display {self._disp_fps:4.1f} fps",
            f"frames {cs.frames}",
            f"ring {self.ring.fill()}/{self.ring.capacity}",
        ]
        if cs.timeouts:
            parts.append(f"timeouts {cs.timeouts}")
        if rs.active or rs.frames_written:
            rec = f"REC {rs.frames_written}"
            if rs.frames_dropped:
                rec += f" (dropped {rs.frames_dropped})"
            parts.append(rec)
        self.statusBar().showMessage("   |   ".join(parts))

    # --- shutdown ----------------------------------------------------------
    def closeEvent(self, event) -> None:
        self._timer.stop()
        if self.recorder.is_recording:
            self.recorder.stop()
        self.capture.stop()
        try:
            self.backend.close()
        except Exception:
            pass
        super().closeEvent(event)
