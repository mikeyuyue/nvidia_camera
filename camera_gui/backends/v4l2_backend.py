"""V4L2 backend for the Vision Components VC MIPI IMX568 on the Jetson.

Scope: this is the deployable *shell*. Frame grabbing goes through OpenCV's V4L2
capture, and camera controls go through ``v4l2-ctl`` (from ``v4l-utils``), which
is the reliable way to reach the VC MIPI custom controls (trigger mode, flash,
exposure, gain) without hand-rolling ioctls. Once you're running on hardware,
the highest-rate path is a direct mmap/DQBUF loop — see ``grab`` for where to
swap that in.

IMPORTANT — confirm these against your module before trusting them:

* ``CONTROL_NAMES`` — the exact v4l2 control IDs the VC MIPI driver exposes.
  Run ``v4l2-ctl -d /dev/video0 --list-ctrls-menus`` and edit the mapping.
* ``TRIGGER_VALUES`` — the integer your driver uses for each trigger mode.
* Pixel format / ROI — set via the device tree mode table + ``--set-fmt-video``.

Nothing here imports OpenCV at module load, so the module is importable (and the
mock backend usable) on a machine without it.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from typing import Optional

import numpy as np

from ..config import CameraConfig, TriggerMode
from .base import CameraBackend


class V4l2Backend(CameraBackend):
    name = "v4l2"

    #: Control names confirmed from `v4l2-ctl --list-ctrls-menus` on this rig
    #: (Tegra/Argus V4L2 interface + VC MIPI controls).
    CONTROL_NAMES = {
        "exposure": "exposure",          # int64, microseconds (default 10000)
        "gain": "gain",                  # int64, 0..48001 step 100 (~milli-dB)
        "fps": "frame_rate",             # int64; sets target rate (mode-capped)
        "trigger_mode": "trigger_mode",  # int 0..7 (VC MIPI)
        "flash": "io_mode",              # int 0..5 (GPIO/flash routing)
        "binning": "binning_mode",       # int 0..7
        "software_trigger": "single_trigger",  # button: write 1 to fire
    }

    #: VC MIPI trigger_mode encoding (0..7). Confirm against the VC "Trigger and
    #: Flash" application note; typical: 0=off/free-run, 1=external, 4=single.
    TRIGGER_VALUES = {
        TriggerMode.FREERUN: 0,
        TriggerMode.EXTERNAL: 1,
        TriggerMode.SOFTWARE: 4,
    }

    def __init__(self, config: CameraConfig, device: str = "/dev/video0",
                 pixel_format: str = "RG10"):
        super().__init__(config)
        self.device = device
        self.pixel_format = pixel_format
        self._cap = None     # V4l2MmapCapture
        self._v4l2ctl = shutil.which("v4l2-ctl")

    # --- lifecycle ---------------------------------------------------------
    def open(self) -> None:
        # Frames are grabbed via a direct V4L2 mmap loop (OpenCV can't decode
        # RG10). Camera controls still go through v4l2-ctl.
        from .v4l2_capture import V4l2MmapCapture

        self._cap = V4l2MmapCapture(self.device)
        self._cap.open()

        # Set the format on both the device (v4l2-ctl, so control ranges like
        # frame_rate are recomputed for the ROI) and our capture fd.
        self._apply_offset()
        self._apply_format()
        w, h = self._effective_size()
        self._cap.set_format(w, h, self.pixel_format)

        # Push the initial control state to the sensor. fps 0 (the default)
        # writes frame_rate=0, i.e. free-run as fast as the ROI allows. An
        # explicit fps is clamped to the mode's max_framerate (416.84 fps here),
        # which is why writing e.g. 97 then 800 on open capped capture at ~417.
        self.set_exposure(self.config.exposure_us)
        self.set_gain(self.config.gain)
        self.set_fps(self.config.fps)
        self.set_trigger_mode(self.config.trigger)
        self.set_flash(self.config.flash_enable)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.close()
            self._cap = None

    def start_streaming(self) -> None:
        if self._cap is not None:
            self._cap.start()

    def stop_streaming(self) -> None:
        if self._cap is not None:
            self._cap.stop()

    # --- frames ------------------------------------------------------------
    def grab(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """Return the next frame as a 2-D ndarray, or None on timeout."""
        if self._cap is None:
            return None
        return self._cap.grab(timeout)

    # --- controls ----------------------------------------------------------
    def set_exposure(self, exposure_us: int) -> None:
        self.config.exposure_us = int(exposure_us)
        self._set_ctrl(self.CONTROL_NAMES["exposure"], int(exposure_us))

    def set_gain(self, gain: float) -> None:
        self.config.gain = float(gain)
        # Most drivers take an integer gain register value; round.
        self._set_ctrl(self.CONTROL_NAMES["gain"], int(round(gain)))

    #: The 'frame_rate' control is expressed in fps x this factor. Confirmed on
    #: this rig. The driver CLAMPS any non-zero value to the mode's
    #: max_framerate (416840 == 416.84 fps, the same for every ROI height and
    #: binning), so an explicit request can't exceed ~417 fps. frame_rate=0
    #: lets the sensor run at its ROI-limited maximum (~770 fps at 608x104).
    FRAME_RATE_FACTOR = 1000

    def set_fps(self, fps: float) -> None:
        self.config.fps = float(fps)
        # Rate is set via the 'frame_rate' control (this Tegra interface ignores
        # --set-parm). Value = fps * FRAME_RATE_FACTOR.
        self._set_ctrl(self.CONTROL_NAMES["fps"],
                       int(round(fps * self.FRAME_RATE_FACTOR)))

    def set_roi(self, x: int, y: int, width: int, height: int) -> None:
        self.config.roi.x, self.config.roi.y = x, y
        self.config.roi.width, self.config.roi.height = width, height
        self._reapply_format()

    def set_binning(self, factor: int) -> None:
        self.config.binning = int(factor)
        # 'binning_mode' is a runtime VC MIPI control. Measured on this rig:
        # 0 = none, 1 = 2x2 (608x104 goes 417 -> 794 fps); 2 and 3 are
        # refused by the driver ("Operation not permitted").
        index = 0 if factor <= 1 else 1
        self._set_ctrl(self.CONTROL_NAMES["binning"], index)
        self._reapply_format()

    def _reapply_format(self) -> None:
        """Re-set the capture format (device + our fd), pausing the stream if
        it's running. The caller may already have stopped it (the UI pauses
        capture around format changes); this is safe either way."""
        if self._cap is None:
            self._apply_offset()
            self._apply_format()
            return
        was_streaming = self._cap.streaming
        if was_streaming:
            self._cap.stop()
        self._apply_offset()
        self._apply_format()
        w, h = self._effective_size()
        self._cap.set_format(w, h, self.pixel_format)
        # The driver clamps frame_rate to the max of the format active when
        # the control was written, and keeps that clamped value after the ROI
        # or binning changes. Re-send it so a smaller ROI can actually run faster.
        self.set_fps(self.config.fps)
        if was_streaming:
            self._cap.start()

    def set_trigger_mode(self, mode: TriggerMode) -> None:
        self.config.trigger = mode
        value = self.TRIGGER_VALUES.get(mode, 0)
        self._set_ctrl(self.CONTROL_NAMES["trigger_mode"], value)

    def set_flash(self, enabled: bool) -> None:
        self.config.flash_enable = bool(enabled)
        # Flash/strobe is routed via 'io_mode' (0..5). The exact index that
        # gates the strobe to exposure is module-specific; 1 is the usual
        # "flash out" — confirm against the VC Trigger & Flash app note.
        self._set_ctrl(self.CONTROL_NAMES["flash"], 1 if enabled else 0)

    def software_trigger(self) -> None:
        # 'single_trigger' is a write-only button control: writing 1 fires one
        # frame (use with trigger_mode = SOFTWARE/single).
        self._set_ctrl(self.CONTROL_NAMES["software_trigger"], 1)

    # --- helpers -----------------------------------------------------------
    #: Largest frame the sensor sends with 2x2 binning on (half of 2464x2064,
    #: rounded down to the 8-row step). Asking for more makes the capture
    #: wait for rows that never arrive: measured, 1232x1040 binned gives no
    #: frames at all while 1232x1032 streams.
    BINNED_MAX = (1232, 1032)

    def _effective_size(self) -> tuple[int, int]:
        # ROI sizes are in output pixels. With 2x2 binning the output is half
        # the sensor, so clamp to that instead of asking for rows that never come.
        w, h = self.config.roi.width, self.config.roi.height
        if self.config.binning > 1:
            w = min(w, self.BINNED_MAX[0])
            h = min(h, self.BINNED_MAX[1])
        return (w, h)

    #: Module parameters added by driver_patches/vc_mipi_roi_offset.patch. The
    #: stock VC driver has no way to move the ROI at runtime: the window is
    #: always at the sensor's top-left (FRAME(0, 0, ...) for the IMX568).
    #: Values are sensor pixels (before binning), read at stream start.
    OFFSET_PARAMS = ("/sys/module/vc_mipi_core/parameters/roi_left",
                     "/sys/module/vc_mipi_core/parameters/roi_top")

    @property
    def roi_offset_supported(self) -> bool:
        return all(os.path.exists(p) for p in self.OFFSET_PARAMS)

    def _apply_offset(self) -> None:
        if not self.roi_offset_supported:
            return
        b = 2 if self.config.binning > 1 else 1
        for path, val in zip(self.OFFSET_PARAMS,
                             (self.config.roi.x * b, self.config.roi.y * b)):
            try:
                with open(path, "w") as f:
                    f.write(str(int(val)))
            except PermissionError:
                # Root-owned sysfs file: allow with a sudoers NOPASSWD rule
                # for tee (see driver_patches/README.md).
                subprocess.run(["sudo", "-n", "tee", path], input=str(int(val)),
                               text=True, capture_output=True, timeout=2.0)

    def _apply_format(self) -> None:
        w, h = self._effective_size()
        self._run_v4l2ctl([
            f"--set-fmt-video=width={w},height={h},"
            f"pixelformat={self.pixel_format}",
        ])

    def _set_ctrl(self, name: str, value: int) -> None:
        if not name:
            return
        self._run_v4l2ctl([f"--set-ctrl={name}={value}"])

    def _run_v4l2ctl(self, args: list[str]) -> None:
        if not self._v4l2ctl:
            return  # v4l-utils not installed; controls are no-ops
        cmd = [self._v4l2ctl, "-d", self.device, *args]
        try:
            subprocess.run(cmd, check=False, capture_output=True, timeout=2.0)
        except Exception:
            pass
