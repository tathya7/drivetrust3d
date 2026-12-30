---
title: DriveTrust3D
emoji: 🚗
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
short_description: Which of VGGT's depths and camera images to trust
models:
- tathyab/drivetrust3d
- facebook/VGGT-1B
preload_from_hub:
- facebook/VGGT-1B config.json,model.safetensors
- tathyab/drivetrust3d vggt_nuscenes_head.json,vggt_nuscenes_head.head.pt
---

# DriveTrust3D demo

[VGGT-1B](https://huggingface.co/facebook/VGGT-1B) with the
[DriveTrust3D module](https://huggingface.co/tathyab/drivetrust3d): a calibrated 90% interval for
every pixel's depth and a verdict for every camera image. The examples are precomputed on
nuScenes-mini with LiDAR; uploaded images run here on ZeroGPU. Code:
[github.com/tathya7/drivetrust3d](https://github.com/tathya7/drivetrust3d) (`demo/space/`).

Camera images in the examples: [nuScenes](https://www.nuscenes.org) by Motional, CC BY-NC-SA 4.0;
not endorsed by Motional. This Space is CC BY-NC-SA 4.0: non-commercial use only. A research demo:
not for operating a vehicle.
