"""The uncertainty module, on a frozen backbone.

- focal.py: camera level. Corrects each camera's depth scale with the true intrinsics (and scores
  how far the backbone misreads each lens), without LiDAR.
- calibrator.py: pixel level. Calibrated depth intervals from the backbone's confidence,
  predicted depth and camera, fitted per backbone and rig.
- intervals.py: the interval methods (constant, backbone confidence, calibrator) behind one
  interface, cross-fitted over scenes or transferred from another rig.

A learned head on the backbone's features comes next, if it beats the calibrator.
"""
