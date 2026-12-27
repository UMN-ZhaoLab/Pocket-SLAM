# Pocket-SLAM (ICRA 2026) with CUDA 11.6, PyTorch 1.12.1 and Python 3.10, as in the README.
#
# Build (about 5 GB of downloads):
#   docker build -t pocket-slam:demo .
#
# Run (NVIDIA GPU with 24 GB; <data> and <work> are writable folders of the host):
#   docker run --rm --gpus all --shm-size=2g --user "$(id -u):$(id -g)" \
#     -v <data>:/data -v <work>:/work pocket-slam:demo
#
# The default command fetches EuRoC V2_01_easy (0.9 GB), computes the IGEV-Stereo depth, runs the
# LSG-SLAM baseline and Pocket-SLAM and compares ATE, PSNR and peak GPU memory. Every finished
# part is kept in <work>, so an interrupted run continues when the same command is given again.
#
# Licences: the image holds the 3DGS rasteriser of Inria/MPII (non-commercial research use) and
# the SuperPoint weights of Magic Leap (no redistribution). Build it yourself, do not publish it.

FROM nvidia/cuda:11.6.2-cudnn8-devel-ubuntu20.04 AS build
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=2 \
    UV_LINK_MODE=copy UV_CACHE_DIR=/tmp/uv
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN curl -LsSf --retry 10 -o /tmp/uv.tgz \
        https://github.com/astral-sh/uv/releases/download/0.5.11/uv-x86_64-unknown-linux-gnu.tar.gz \
    && tar -xzf /tmp/uv.tgz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tgz \
    && uv venv --python 3.10 /opt/venv
RUN curl -fL --retry 30 --retry-delay 5 -C - -o /tmp/torch-1.12.1+cu116-cp310-cp310-linux_x86_64.whl \
        https://download.pytorch.org/whl/cu116/torch-1.12.1%2Bcu116-cp310-cp310-linux_x86_64.whl \
    && uv pip install --python /opt/venv/bin/python --no-cache typing_extensions==4.9.0 \
        /tmp/torch-1.12.1+cu116-cp310-cp310-linux_x86_64.whl \
    && rm /tmp/torch-*.whl
RUN uv pip install --python /opt/venv/bin/python --no-cache --no-deps \
        https://download.pytorch.org/whl/cu116/torchvision-0.13.1%2Bcu116-cp310-cp310-linux_x86_64.whl
COPY docker/requirements.txt /tmp/requirements.txt
RUN uv pip install --python /opt/venv/bin/python --no-cache -r /tmp/requirements.txt
COPY diff-gaussian-rasterization-w-depth.git /tmp/raster
RUN cd /tmp/raster \
    && TORCH_CUDA_ARCH_LIST="7.0;7.5;8.0;8.6" MAX_JOBS=2 \
       /opt/venv/bin/python setup.py install --single-version-externally-managed --record /tmp/record.txt

FROM ubuntu:20.04
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl libgl1 libglib2.0-0 libgomp1 libx11-6 libxext6 libsm6 libxrender1 \
        libegl1 libusb-1.0-0 unzip \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/python /opt/python
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
    TORCH_HOME=/opt/torch_home MPLCONFIGDIR=/tmp/mpl WANDB_MODE=disabled

# Released weights. sceneflow.pth is the README's Google Drive file; LSG-SLAM keeps the same name.
WORKDIR /opt/pocket-slam
RUN set -e; base=https://raw.githubusercontent.com/lsg-slam/LSG-SLAM/2b8cfdba02d7010ea18a5c02d3fc227253804fee; \
    for f in sp_lg/superpoint_v1.pth sp_lg/superpoint_lightglue.pth \
             third_party/TransVPR/TransVPR_MSLS.pth \
             third_party/IGEV-Stereo/pretrained_models/sceneflow.pth; do \
        curl -fsSL --retry 20 --retry-delay 5 --create-dirs -o "$f" "$base/$f"; \
    done; \
    printf '%s  %s\n' \
      52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e sp_lg/superpoint_v1.pth \
      6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a sp_lg/superpoint_lightglue.pth \
      332fe2e4a8aeac85c4a641a83c47cc029e0b55340274945ebbef9b3ec701936b third_party/TransVPR/TransVPR_MSLS.pth \
      ce482e600c5c08f647b2728553bec73e212ed965be43f7ec41ac6cfd2b11916d third_party/IGEV-Stereo/pretrained_models/sceneflow.pth \
      | sha256sum -c -
# ImageNet weights that the code loads by itself: AlexNet (LPIPS) and MobileNetV2 (inside IGEV).
RUN python -c "import torchvision, timm; torchvision.models.alexnet(pretrained=True); timm.create_model('mobilenetv2_100', pretrained=True, features_only=True)" \
    && chmod -R a+rX /opt/torch_home

COPY . /opt/pocket-slam
# run_lsg_pipeline_v2.py also writes its summary to this fixed path of the authors' machine.
RUN mkdir -p /mnt/hdd/lls/pocket_slam_results /data /work \
    && chmod 1777 /mnt/hdd/lls/pocket_slam_results /data /work \
    && chmod -R a+rX /opt/pocket-slam
USER 1000:1000
ENV HOME=/tmp
CMD ["bash", "docker/run_demo.sh"]
