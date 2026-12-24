"""The uncertainty module, on a frozen backbone.

- module.py: the entry point. TrustModule.fit on LiDAR-scored data of one backbone and rig, save,
  load, and apply to a clip: corrected depth with a calibrated interval per pixel, and a trust
  verdict per camera image.
- focal.py: camera level. Corrects each camera's depth scale with the true intrinsics (and scores
  how far the backbone misreads each lens), without LiDAR.
- calibrator.py: pixel level. Calibrated depth intervals from the backbone's confidence,
  predicted depth and camera, fitted per backbone and rig.
- rig.py: camera level. How far the backbone turns each camera from its known place on the rig.
- intervals.py: for evaluation. The interval methods (constant, backbone confidence, calibrator)
  behind one interface, cross-fitted over scenes or transferred from another rig.

A learned head on the backbone's features comes next, if it beats the calibrator.
"""

from drivetrust3d.uncertainty.module import Trust, TrustModule, ViewTrust, lidar_scale, view_confidence

__all__ = ["Trust", "TrustModule", "ViewTrust", "lidar_scale", "view_confidence"]
