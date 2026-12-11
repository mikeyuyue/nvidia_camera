# VC MIPI driver patch: movable ROI (roi_left / roi_top)

The stock `vc_mipi_core` driver (VC-MIPI-modules/vc_mipi_nvidia, L4T 36.4) always
places the ROI at the sensor's top-left corner: `vc_core_calculate_roi()` uses
`FRAME(0, 0, 2464, 2064)` from `vc_mipi_modules.c` plus the device-tree mode's
`left/top` (0). There is no V4L2 control or selection API for the offset, so the
GUI's X/Y can't move the window without changing the driver.

`vc_mipi_roi_offset.patch` adds two module parameters,
`/sys/module/vc_mipi_core/parameters/roi_left` and `roi_top` (sensor pixels,
before binning). They are added to the window origin at the next stream start and
clamped so the window stays on the sensor (left rounded down to 8, top to 2).
Default 0 = stock behaviour. The GUI writes them automatically when they exist.

## Install on the Jetson (not done yet: changes the kernel module)

```bash
cd ~/Documents/vc_github/vc_mipi_nvidia
patch -p1 < ~/nvidia_camera/driver_patches/vc_mipi_roi_offset.patch
./bin/build.sh -m                      # rebuild the modules
M=/lib/modules/$(uname -r)/updates/drivers/media/i2c
sudo cp $M/vc_mipi_core.ko $M/vc_mipi_core.ko.orig     # backup
# copy the new vc_mipi_core.ko from the build output into $M, then:
sudo depmod -a && sudo reboot
```

Let the GUI (normal user) write the parameters without a password:

```bash
echo "$USER ALL=(root) NOPASSWD: /usr/bin/tee /sys/module/vc_mipi_core/parameters/roi_left, /usr/bin/tee /sys/module/vc_mipi_core/parameters/roi_top" | sudo tee /etc/sudoers.d/vc_roi
sudo chmod 440 /etc/sudoers.d/vc_roi
```

Undo: copy `vc_mipi_core.ko.orig` back, `sudo depmod -a`, reboot.
