# The demo's GPU worker on RunPod Serverless (drivetrust3d/serve.py). RunPod builds it from this
# repository; nothing is copied from the build folder, so it builds the same from any context.
FROM pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime

# git for the pip installs below; libgl1 and libglib2.0-0 for OpenCV, which vggt depends on.
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# The constraint keeps the image's CUDA build of torch: without it, pip could fetch a torchvision
# that needs a newer torch, built for another CUDA.
ARG REF=v0.2
RUN printf "torch==2.8.0\ntorchvision==0.23.0\n" > /tmp/constraints.txt \
    && pip install --no-cache-dir -c /tmp/constraints.txt \
       "drivetrust3d[vggt,serve] @ git+https://github.com/tathya7/drivetrust3d@${REF}"

# The module (3 MB) goes into the image. VGGT's weights (5 GB) come from RunPod's cached model,
# or download on the worker's first start.
ENV HF_HOME=/opt/hf
RUN python -c "from drivetrust3d.run import load_module; load_module('hf:tathyab/drivetrust3d/vggt_nuscenes_head.json')"

CMD ["python", "-u", "-m", "drivetrust3d.serve"]
