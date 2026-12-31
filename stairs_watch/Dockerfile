FROM python:3.12-slim
RUN pip install --no-cache-dir --only-binary=:all: \
    opencv-python-headless==4.11.0.86 numpy==2.2.6 paho-mqtt==2.1.0
WORKDIR /app
COPY app.py test_watch.py ./
RUN python3 -B test_watch.py
LABEL io.hass.type="addon" io.hass.arch="aarch64" io.hass.version="1.3.0" \
      org.opencontainers.image.source="https://github.com/idozuck/ha-stairs-watch"
ENV OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 OMP_NUM_THREADS=1
ENTRYPOINT ["python3", "-u", "/app/app.py"]
