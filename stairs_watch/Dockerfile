FROM python:3.12-slim
RUN pip install --no-cache-dir --only-binary=:all: \
    opencv-python-headless==4.11.0.86 numpy==2.2.6 paho-mqtt==2.1.0
WORKDIR /app
ADD --checksum=sha256:4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186 --chmod=644 \
    https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_nanodet/object_detection_nanodet_2022nov.onnx nanodet.onnx
COPY app.py detector.py direction.py test_watch.py ./
RUN python3 -B test_watch.py
LABEL io.hass.type="addon" io.hass.arch="aarch64" io.hass.version="1.2.1" \
      org.opencontainers.image.source="https://github.com/idozuck/ha-stairs-watch"
ENV OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=2
ENTRYPOINT ["python3", "-u", "/app/app.py"]
