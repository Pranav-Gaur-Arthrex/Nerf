"""
Basler Camera Utilities
========================
Complete wrapper for Basler ace 2 USB3 cameras via pypylon.

Provides fine-grained control over:
  - Resolution (Width, Height, ROI offsets)
  - Frame rate (AcquisitionFrameRate)
  - Exposure (ExposureTime, ExposureAuto)
  - Gain (Gain, GainAuto, GainAutoLimits)
  - White balance (BalanceWhiteAuto)
  - Pixel format (BGR8, Mono8, etc.)
  - Grab strategy (LatestImageOnly, OneByOne)

Usage:
    from utils.basler_camera import BaslerCamera

    cam = BaslerCamera()
    cam.open()
    cam.set_exposure(15000)
    cam.set_fps(10)
    ok, frame = cam.grab()
    cam.close()
"""

import json
import os
import sys
import numpy as np
import cv2
from typing import Optional, Tuple, Dict, Any

# On Windows, pypylon needs the Pylon SDK runtime DLLs to be discoverable
# before the first import. Add the default install path if it exists.
if sys.platform == "win32":
    _pylon_rt = r"C:\Program Files\Basler\pylon\Runtime\x64"
    if os.path.isdir(_pylon_rt):
        os.add_dll_directory(_pylon_rt)


class BaslerCamera:
    """
    Full-featured Basler camera controller.
    Wraps pypylon with clean API and proper error handling.
    """

    def __init__(self):
        self.camera = None
        self._pylon = None
        self._genicam = None
        self._nm = None          # node map reference
        self._is_grabbing = False

    # ═══════════════════════════════════════════
    #  CONNECTION
    # ═══════════════════════════════════════════

    def find_devices(self) -> list:
        """
        Enumerate all connected Basler cameras.

        Returns:
            List of dicts with device info:
            [{"model": "a2A2590-60ucBAS", "serial": "40690501", "class": "BaslerUsb"}, ...]
        """
        from pypylon import pylon
        tl = pylon.TlFactory.GetInstance()
        devices = tl.EnumerateDevices()
        return [
            {
                "model": d.GetModelName(),
                "serial": d.GetSerialNumber(),
                "class": d.GetDeviceClass(),
            }
            for d in devices
        ]

    def open(self, serial: str = None) -> Tuple[bool, str]:
        """
        Open connection to a Basler camera.

        Args:
            serial: Specific camera serial number. None = use first found.

        Returns:
            (success, message) tuple
        """
        try:
            from pypylon import pylon, genicam
            self._pylon = pylon
            self._genicam = genicam
        except ImportError:
            return False, "pypylon not installed. Run: pip install pypylon"

        try:
            tl = pylon.TlFactory.GetInstance()

            if serial:
                # Find specific camera by serial number
                di = pylon.DeviceInfo()
                di.SetSerialNumber(serial)
                self.camera = pylon.InstantCamera(tl.CreateDevice(di))
            else:
                # Use first available camera
                self.camera = pylon.InstantCamera(tl.CreateFirstDevice())

            self.camera.Open()
            self._nm = self.camera.GetNodeMap()

            model = self.camera.GetDeviceInfo().GetModelName()
            sn = self.camera.GetDeviceInfo().GetSerialNumber()
            return True, f"Connected: {model} (SN: {sn})"

        except Exception as e:
            self.camera = None
            return False, f"Failed to open camera: {e}"

    def close(self):
        """Close the camera connection and release resources."""
        if self.camera is not None:
            try:
                if self._is_grabbing:
                    self.stop_grabbing()
                self.camera.Close()
            except Exception:
                pass
            self.camera = None
            self._nm = None
            self._is_grabbing = False

    def is_open(self) -> bool:
        """Check if camera is connected and open."""
        return self.camera is not None and self.camera.IsOpen()

    # ═══════════════════════════════════════════
    #  RESOLUTION & ROI
    # ═══════════════════════════════════════════

    def set_resolution(self, width: int, height: int,
                       offset_x: int = 0, offset_y: int = 0):
        """
        Set camera resolution and region of interest (ROI).

        The width/height are automatically aligned to the camera's
        increment requirements (e.g., multiples of 2 or 4).

        Args:
            width:    Desired image width in pixels
            height:   Desired image height in pixels
            offset_x: X offset for ROI (default 0 = top-left)
            offset_y: Y offset for ROI (default 0 = top-left)
        """
        self._require_open()

        # Reset offsets first (order matters for Basler cameras)
        if hasattr(self.camera, "OffsetX"):
            self.camera.OffsetX.SetValue(0)
        if hasattr(self.camera, "OffsetY"):
            self.camera.OffsetY.SetValue(0)

        # Align to camera's increment requirements
        w_inc = self.camera.Width.GetInc()
        h_inc = self.camera.Height.GetInc()
        w_max = self.camera.Width.GetMax()
        h_max = self.camera.Height.GetMax()

        w = min(int(width), w_max)
        h = min(int(height), h_max)
        w = (w // w_inc) * w_inc
        h = (h // h_inc) * h_inc

        self.camera.Width.SetValue(w)
        self.camera.Height.SetValue(h)

        # Set offsets if requested
        if offset_x > 0 and hasattr(self.camera, "OffsetX"):
            ox_inc = self.camera.OffsetX.GetInc() if hasattr(self.camera.OffsetX, "GetInc") else 1
            offset_x = (int(offset_x) // ox_inc) * ox_inc
            self.camera.OffsetX.SetValue(offset_x)
        if offset_y > 0 and hasattr(self.camera, "OffsetY"):
            oy_inc = self.camera.OffsetY.GetInc() if hasattr(self.camera.OffsetY, "GetInc") else 1
            offset_y = (int(offset_y) // oy_inc) * oy_inc
            self.camera.OffsetY.SetValue(offset_y)

    def get_resolution(self) -> Dict[str, int]:
        """
        Get current resolution and ROI settings.

        Returns:
            {"width": 2592, "height": 1944, "offset_x": 0, "offset_y": 0,
             "max_width": 2592, "max_height": 1944}
        """
        self._require_open()
        return {
            "width": self.camera.Width.GetValue(),
            "height": self.camera.Height.GetValue(),
            "offset_x": self.camera.OffsetX.GetValue() if hasattr(self.camera, "OffsetX") else 0,
            "offset_y": self.camera.OffsetY.GetValue() if hasattr(self.camera, "OffsetY") else 0,
            "max_width": self.camera.Width.GetMax(),
            "max_height": self.camera.Height.GetMax(),
        }

    # ═══════════════════════════════════════════
    #  FRAME RATE
    # ═══════════════════════════════════════════

    def set_fps(self, fps: float):
        """
        Set the acquisition frame rate.

        This enables frame rate control and sets the desired FPS.
        The actual FPS may be limited by exposure time and bandwidth.

        Args:
            fps: Desired frames per second (e.g., 10.0, 30.0, 60.0)
        """
        self._require_open()
        genicam = self._genicam

        # Enable frame rate control
        n = self._nm.GetNode("AcquisitionFrameRateEnable")
        if n is not None and genicam.IsAvailable(n) and genicam.IsWritable(n):
            n.SetValue(True)

        # Set frame rate value
        n = self._nm.GetNode("AcquisitionFrameRate")
        if n is not None and genicam.IsAvailable(n) and genicam.IsWritable(n):
            n.SetValue(float(fps))

    def get_fps(self) -> float:
        """
        Get the current acquisition frame rate.

        Returns:
            Current FPS setting (float)
        """
        self._require_open()
        n = self._nm.GetNode("AcquisitionFrameRate")
        if n is not None and self._genicam.IsAvailable(n):
            return float(n.GetValue())
        return 0.0

    def get_resulting_fps(self) -> float:
        """
        Get the actual resulting frame rate (may differ from set FPS
        due to exposure time, bandwidth, or other limitations).

        Returns:
            Actual FPS the camera is achieving
        """
        self._require_open()
        n = self._nm.GetNode("ResultingFrameRate")
        if n is not None and self._genicam.IsAvailable(n):
            return float(n.GetValue())
        return self.get_fps()

    # ═══════════════════════════════════════════
    #  EXPOSURE
    # ═══════════════════════════════════════════

    def set_exposure(self, exposure_us: float):
        """
        Set manual exposure time.

        Disables auto-exposure and sets a fixed exposure value.
        Longer exposure = brighter image but more motion blur.

        Args:
            exposure_us: Exposure time in microseconds
                         Typical range: 100 (very fast) to 200000 (very slow)
                         Arthroscope typical: 10000–20000 us
        """
        self._require_open()

        # Disable auto-exposure first
        self._set_enum("ExposureAuto", "Off")

        # Set exposure time
        self.camera.ExposureTime.SetValue(float(exposure_us))

    def set_auto_exposure(self, mode: str = "Continuous"):
        """
        Enable automatic exposure control.

        Args:
            mode: "Continuous" — camera continuously adjusts exposure
                  "Once"       — camera adjusts once then holds
                  "Off"        — manual control (use set_exposure instead)
        """
        self._require_open()
        self._set_enum("ExposureAuto", mode)

    def get_exposure(self) -> Dict[str, Any]:
        """
        Get current exposure settings.

        Returns:
            {"exposure_us": 15000.0, "auto": "Off",
             "min_us": 10.0, "max_us": 200000.0}
        """
        self._require_open()
        result = {
            "exposure_us": self.camera.ExposureTime.GetValue(),
            "min_us": self.camera.ExposureTime.GetMin(),
            "max_us": self.camera.ExposureTime.GetMax(),
        }
        n = self._nm.GetNode("ExposureAuto")
        if n is not None and self._genicam.IsAvailable(n):
            result["auto"] = n.GetCurrentEntry().GetSymbolic()
        else:
            result["auto"] = "N/A"
        return result

    # ═══════════════════════════════════════════
    #  GAIN
    # ═══════════════════════════════════════════

    def set_gain(self, gain_db: float):
        """
        Set manual gain value.

        Disables auto-gain and sets a fixed gain.
        Higher gain = brighter image but more noise.

        Args:
            gain_db: Gain in dB (typically 0.0 to 24.0)
                     0 = no amplification, 12 = moderate, 24 = max (noisy)
        """
        self._require_open()
        self._set_enum("GainAuto", "Off")
        self.camera.Gain.SetValue(float(gain_db))

    def set_auto_gain(self, mode: str = "Continuous",
                      lower_limit: float = 0.0,
                      upper_limit: float = 12.0):
        """
        Enable automatic gain control with optional limits.

        Args:
            mode:        "Continuous", "Once", or "Off"
            lower_limit: Minimum gain in dB (default 0.0)
            upper_limit: Maximum gain in dB (default 12.0, prevents noisy images)
        """
        self._require_open()
        genicam = self._genicam

        self._set_enum("GainAuto", mode)

        # Set gain limits if available
        n = self._nm.GetNode("AutoGainLowerLimit")
        if n is not None and genicam.IsAvailable(n) and genicam.IsWritable(n):
            n.SetValue(float(lower_limit))

        n = self._nm.GetNode("AutoGainUpperLimit")
        if n is not None and genicam.IsAvailable(n) and genicam.IsWritable(n):
            n.SetValue(float(upper_limit))

    def get_gain(self) -> Dict[str, Any]:
        """
        Get current gain settings.

        Returns:
            {"gain_db": 5.0, "auto": "Continuous", "min_db": 0.0, "max_db": 24.0}
        """
        self._require_open()
        result = {
            "gain_db": self.camera.Gain.GetValue(),
            "min_db": self.camera.Gain.GetMin(),
            "max_db": self.camera.Gain.GetMax(),
        }
        n = self._nm.GetNode("GainAuto")
        if n is not None and self._genicam.IsAvailable(n):
            result["auto"] = n.GetCurrentEntry().GetSymbolic()
        else:
            result["auto"] = "N/A"
        return result

    # ═══════════════════════════════════════════
    #  WHITE BALANCE
    # ═══════════════════════════════════════════

    def set_auto_white_balance(self, mode: str = "Continuous"):
        """
        Set white balance mode.

        Args:
            mode: "Continuous" — camera continuously adjusts WB
                  "Once"       — camera adjusts once then holds
                  "Off"        — manual WB (use set_white_balance)
        """
        self._require_open()
        self._set_enum("BalanceWhiteAuto", mode)

    def set_white_balance(self, red: float, green: float, blue: float):
        """
        Set manual white balance ratios.

        Args:
            red:   Red channel multiplier (typically 1.0–3.0)
            green: Green channel multiplier (typically 1.0)
            blue:  Blue channel multiplier (typically 1.0–3.0)
        """
        self._require_open()
        self._set_enum("BalanceWhiteAuto", "Off")

        try:
            self.camera.BalanceRatioSelector.SetValue("Red")
            self.camera.BalanceRatio.SetValue(float(red))
            self.camera.BalanceRatioSelector.SetValue("Green")
            self.camera.BalanceRatio.SetValue(float(green))
            self.camera.BalanceRatioSelector.SetValue("Blue")
            self.camera.BalanceRatio.SetValue(float(blue))
        except Exception:
            pass  # not all cameras support manual WB

    # ═══════════════════════════════════════════
    #  PIXEL FORMAT
    # ═══════════════════════════════════════════

    def set_pixel_format(self, fmt: str = "BGR8"):
        """
        Set the output pixel format.

        Args:
            fmt: Pixel format string. Common options:
                 "BGR8"    — 8-bit BGR (default, OpenCV-compatible)
                 "RGB8"    — 8-bit RGB
                 "Mono8"   — 8-bit grayscale
                 "BayerRG8" — Raw Bayer pattern
                 "YCbCr422_8" — YCbCr format
        """
        self._require_open()
        self.camera.PixelFormat.SetValue(fmt)

    def get_pixel_format(self) -> str:
        """Get current pixel format."""
        self._require_open()
        return self.camera.PixelFormat.GetValue()

    # ═══════════════════════════════════════════
    #  GAMMA & BLACK LEVEL
    # ═══════════════════════════════════════════

    def set_gamma(self, gamma: float):
        """
        Set gamma correction value.

        Args:
            gamma: Gamma value (typically 0.25 to 4.0, 1.0 = linear)
                   < 1.0 = brighter shadows, > 1.0 = darker shadows
        """
        self._require_open()
        try:
            n = self._nm.GetNode("GammaEnable")
            if n is not None and self._genicam.IsWritable(n):
                n.SetValue(True)
            self.camera.Gamma.SetValue(float(gamma))
        except Exception:
            pass

    def set_black_level(self, level: float):
        """
        Set the black level (pedestal/offset).

        Args:
            level: Black level value (typically 0.0 to 255.0)
                   Higher = brighter blacks, prevents clipping
        """
        self._require_open()
        try:
            self.camera.BlackLevel.SetValue(float(level))
        except Exception:
            pass

    # ═══════════════════════════════════════════
    #  GRABBING
    # ═══════════════════════════════════════════

    def start_grabbing(self, strategy: str = "latest"):
        """
        Start continuous frame acquisition.

        Args:
            strategy: "latest"  — always get the newest frame (drops old ones)
                      "one_by_one" — process every frame in order
        """
        self._require_open()
        pylon = self._pylon

        if strategy == "latest":
            strat = pylon.GrabStrategy_LatestImageOnly
        else:
            strat = pylon.GrabStrategy_OneByOne

        self.camera.StartGrabbing(strat)
        self._is_grabbing = True

    def stop_grabbing(self):
        """Stop continuous frame acquisition."""
        if self.camera is not None and self._is_grabbing:
            try:
                self.camera.StopGrabbing()
            except Exception:
                pass
            self._is_grabbing = False

    def grab(self, timeout_ms: int = 2000) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Grab a single frame from the camera.

        If grabbing hasn't been started, this starts and stops it automatically
        (single-shot mode).

        Args:
            timeout_ms: Maximum time to wait for a frame in milliseconds

        Returns:
            (success, frame) where frame is a BGR numpy array or None
        """
        self._require_open()
        pylon = self._pylon

        single_shot = not self._is_grabbing
        if single_shot:
            self.start_grabbing()

        try:
            grab = self.camera.RetrieveResult(timeout_ms, pylon.TimeoutHandling_Return)
            if grab is None or not grab.GrabSucceeded():
                if grab is not None:
                    grab.Release()
                return False, None
            frame = grab.GetArray().copy()
            grab.Release()

            # Convert Bayer raw formats to BGR for OpenCV compatibility
            fmt = self.get_pixel_format()
            bayer_map = {
                "BayerRG8": cv2.COLOR_BayerRG2BGR,
                "BayerBG8": cv2.COLOR_BayerBG2BGR,
                "BayerGR8": cv2.COLOR_BayerGR2BGR,
                "BayerGB8": cv2.COLOR_BayerGB2BGR,
            }
            if fmt in bayer_map:
                frame = cv2.cvtColor(frame, bayer_map[fmt])

            return True, frame
        except Exception as e:
            return False, None
        finally:
            if single_shot:
                self.stop_grabbing()

    # ═══════════════════════════════════════════
    #  INFO & STATUS
    # ═══════════════════════════════════════════

    def get_info(self) -> Dict[str, Any]:
        """
        Get complete camera information and current settings.

        Returns dict with all readable parameters.
        """
        if not self.is_open():
            return {"connected": False}

        info = {
            "connected": True,
            "model": self.camera.GetDeviceInfo().GetModelName(),
            "serial": self.camera.GetDeviceInfo().GetSerialNumber(),
            "device_class": self.camera.GetDeviceInfo().GetDeviceClass(),
        }
        info.update(self.get_resolution())
        info["fps"] = self.get_fps()
        info.update(self.get_exposure())
        info.update(self.get_gain())
        info["pixel_format"] = self.get_pixel_format()
        info["is_grabbing"] = self._is_grabbing

        return info

    def print_info(self):
        """Print a formatted summary of camera info to console."""
        info = self.get_info()
        if not info.get("connected"):
            print("Camera: Not connected")
            return

        print(f"Camera:      {info['model']} (SN: {info['serial']})")
        print(f"Resolution:  {info['width']}x{info['height']} (max: {info['max_width']}x{info['max_height']})")
        print(f"FPS:         {info['fps']:.1f}")
        print(f"Exposure:    {info['exposure_us']:.0f} us (auto: {info.get('auto', 'N/A')})")
        print(f"Gain:        {info['gain_db']:.1f} dB (auto: {info.get('auto', 'N/A')})")
        print(f"Pixel fmt:   {info['pixel_format']}")
        print(f"Grabbing:    {info['is_grabbing']}")

    # ═══════════════════════════════════════════
    #  APPLY PRESET CONFIGURATIONS
    # ═══════════════════════════════════════════

    def apply_arthroscope_preset(self):
        """
        Apply default settings optimized for the Basler a2A2590 arthroscope.

        Settings:
          - Full resolution 2592x1944
          - 10 FPS
          - Manual exposure 15000 us
          - Auto gain (continuous, capped at 12 dB)
          - BGR8 pixel format
        """
        self.set_resolution(2592, 1944)
        self.set_pixel_format("BGR8")
        self.set_fps(10.0)
        self.set_exposure(15000.0)
        self.set_auto_gain("Continuous", lower_limit=0.0, upper_limit=12.0)

    def apply_fast_preview_preset(self):
        """
        Apply settings for fast preview (lower res, higher FPS).

        Settings:
          - 1296x972 (2x2 binned equivalent via ROI)
          - 30 FPS
          - Auto exposure
          - Auto gain
        """
        self.set_resolution(1296, 972)
        self.set_pixel_format("BGR8")
        self.set_fps(30.0)
        self.set_auto_exposure("Continuous")
        self.set_auto_gain("Continuous", upper_limit=12.0)

    # ═══════════════════════════════════════════
    #  INTERNAL HELPERS
    # ═══════════════════════════════════════════

    def _require_open(self):
        """Raise error if camera is not open."""
        if not self.is_open():
            raise RuntimeError("Camera not open. Call .open() first.")

    def _set_enum(self, node_name: str, value: str):
        """Safely set an enumeration node value."""
        genicam = self._genicam
        n = self._nm.GetNode(node_name)
        if n is not None and genicam.IsAvailable(n) and genicam.IsWritable(n):
            n.SetValue(value)

    def __enter__(self):
        """Context manager: open camera."""
        self.open()
        return self

    def __exit__(self, *args):
        """Context manager: close camera."""
        self.close()

    def __del__(self):
        """Destructor: ensure camera is released."""
        self.close()


# ═══════════════════════════════════════════════
#  INTRINSICS LOADER
# ═══════════════════════════════════════════════

def load_intrinsics(path: str = "configs/camera.json"):
    """
    Load camera intrinsic matrix K and distortion coefficients D
    from a calibration JSON file.

    Args:
        path: Path to JSON file containing K (3x3) and D (4x1) arrays

    Returns:
        K (3x3 np.float32), D (Nx1 np.float32), width (int), height (int)
    """
    with open(path, "r") as f:
        data = json.load(f)

    K_raw = data["K"]
    if isinstance(K_raw[0], list):
        K = np.array(K_raw, np.float32)
    else:
        K = np.array(K_raw, np.float32).reshape(3, 3)

    D = np.array(data["D"], np.float32).flatten()
    w = int(data.get("image_width", 2592))
    h = int(data.get("image_height", 1944))
    return K, D, w, h
