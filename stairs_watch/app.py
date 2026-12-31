"""Stairs Watch: idle until an MQTT trigger, then watch the camera for a few seconds."""
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|analyzeduration;500000|probesize;200000",
)
# The idle MQTT listener never imports the vision libraries.
if __name__ != "__main__" or "--worker" in sys.argv:
    import cv2
    import numpy as np

TRIGGER, RESULT, STATUS = "stairs_watch/trigger", "stairs_watch/result", "stairs_watch/status"
MEDIA = Path("/media/stairs-watch")
KEEP_IMAGES = 50
WINDOW = 5.0
MAX_TRIGGER_AGE = WINDOW
WORKER_IDLE = 5
MOTION_MIN_AREA = 100
MOTION_GLOBAL_LIMIT = 0.60
RECONNECT = 5
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")


class LatestFrame:
    """Keep only the newest frame and its local receipt timestamp."""
    def __init__(self, source):
        self.source, self.frame, self.number, self.captured_at = source, None, 0, None
        self.stopping = threading.Event()
        self.ready = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stopping.is_set():
            capture = cv2.VideoCapture()
            try:
                # One decoding thread is plenty for the substream and leaves the Pi free.
                opened = capture.open(self.source, cv2.CAP_FFMPEG, [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000,
                    cv2.CAP_PROP_N_THREADS, 1])
                if opened:
                    logging.info("Camera stream open.")
                while opened and not self.stopping.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        break
                    with self.ready:
                        self.frame, self.number, self.captured_at = frame, self.number + 1, time.monotonic()
                        self.ready.notify_all()
            finally:
                capture.release()
                with self.ready:
                    self.frame, self.captured_at = None, None
                    self.ready.notify_all()
            if self.stopping.is_set():
                break
            logging.warning("Camera stream lost. Retrying in %s s.", RECONNECT)
            self.stopping.wait(RECONNECT)

    def next(self, after, timeout):
        with self.ready:
            self.ready.wait_for(lambda: self.number > after and self.frame is not None, timeout)
            if self.number > after and self.frame is not None:
                return self.number, self.frame, self.captured_at
            return after, None, None

    def close(self):
        self.stopping.set()
        self.thread.join(8)


class Motion:
    """Detect a sufficiently large, localized pixel change, without an AI model."""
    def __init__(self):
        self.previous = None
        self.kernel = np.ones((3, 3), np.uint8)

    def update(self, frame):
        gray = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA),
                                             cv2.COLOR_BGR2GRAY), (5, 5), 0)
        previous, self.previous = self.previous, gray
        if previous is None:
            return 0
        mask = cv2.threshold(cv2.absdiff(gray, previous), 14, 255, cv2.THRESH_BINARY)[1]
        # Reject near-global changes such as switching the light or infrared filter.
        if cv2.countNonZero(mask) > MOTION_GLOBAL_LIMIT * mask.size:
            return 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        return int(stats[1:, cv2.CC_STAT_AREA].max()) if count > 1 else 0


def watch(frames, received, clock=time.monotonic, motion=None):
    """A motion trigger opens exactly five seconds, including camera startup."""
    deadline = received + WINDOW
    motion = motion or Motion()
    first_frame = None
    checks, peak_area, number = 0, 0, 0
    verdict, shown = "nobody", None
    while clock() < deadline:
        number, frame, captured_at = frames.next(number, max(0.0, deadline - clock()))
        if frame is None or captured_at is None:
            break
        # Never use frames received before the sensor trigger or after the deadline.
        if captured_at < received:
            continue
        if captured_at > deadline or clock() > deadline:
            break
        if first_frame is None:
            first_frame = captured_at
        area = motion.update(frame)
        checks += 1
        peak_area = max(peak_area, area)
        if area >= MOTION_MIN_AREA:
            verdict, shown = "down", frame
            break
    if first_frame is None or checks < 2:
        verdict = "camera_error"
    details = {"checks": checks, "motion_area": peak_area,
               "first_frame_s": round(first_frame - received, 3) if first_frame is not None else None,
               "total_s": round(clock() - received, 3)}
    return verdict, shown, details


def save_image(frame):
    MEDIA.mkdir(parents=True, exist_ok=True)
    name = f"down_{time.time_ns() // 1_000_000}.jpg"
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise OSError("image could not be encoded")
    (MEDIA / name).write_bytes(data.tobytes())
    for old in sorted(MEDIA.glob("down_*.jpg"))[:-KEEP_IMAGES]:
        old.unlink(missing_ok=True)
    return "/media/local/stairs-watch/" + name


def connect_mqtt(triggers):
    from paho.mqtt import client as mqtt

    request = Request("http://supervisor/services/mqtt",
                      headers={"Authorization": "Bearer " + os.environ["SUPERVISOR_TOKEN"]})
    with urlopen(request, timeout=10) as response:
        settings = json.load(response)["data"]
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.username_pw_set(settings["username"], settings["password"])
    client.will_set(STATUS, "offline", retain=True)

    def on_connect(client, *_):
        client.subscribe(TRIGGER)
        client.publish(STATUS, "online", retain=True)

    def on_message(_client, _data, message):
        if not message.retain:
            try:
                triggers.put_nowait(time.monotonic())
            except queue.Full:
                pass

    client.on_connect, client.on_message = on_connect, on_message
    client.connect_async(settings["host"], settings["port"], 30)
    client.loop_start()
    return client


def main():
    options = json.loads(Path("/data/options.json").read_text())
    source = options.get("camera_url", "").strip()
    if not source:
        logging.warning("camera_url is empty. Fill it in on the Configuration tab.")
        while True:
            time.sleep(3600)
    if "--worker" in sys.argv:
        return worker(options, source)
    triggers = queue.Queue(maxsize=1)
    while True:
        try:
            client = connect_mqtt(triggers)
            break
        except Exception as exc:  # The broker may start after us.
            logging.warning("MQTT not ready (%s)", type(exc).__name__)
            time.sleep(10)
    logging.info("Idle. Waiting for a motion trigger.")
    child = None
    while True:
        try:
            received = triggers.get(timeout=WORKER_IDLE if child else None)
        except queue.Empty:
            close_worker(child)
            child = None
            logging.info("Idle. Released camera.")
            continue
        if time.monotonic() - received > MAX_TRIGGER_AGE:
            continue
        try:
            if child is None or child.poll() is not None:
                child = subprocess.Popen([sys.executable, "-u", __file__, "--worker"],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            timer = threading.Timer(max(0.1, received + WINDOW - time.monotonic()) + 2, child.kill)
            timer.start()
            try:
                print(received, file=child.stdin, flush=True)
                result = json.loads(child.stdout.readline())
            finally:
                timer.cancel()
        except Exception as exc:
            close_worker(child)
            child = None
            logging.warning("Worker unavailable (%s)", type(exc).__name__)
            result = {"direction": "error", "error": type(exc).__name__}
        result["trigger_to_result_s"] = round(time.monotonic() - received, 3)
        client.publish(RESULT, json.dumps(result))
        logging.info("%s", json.dumps(result))


def close_worker(child):
    if child is None:
        return
    if child.poll() is None:
        child.terminate()
    try:
        child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
    child.stdin.close()
    child.stdout.close()


def worker(options, source):
    # Reserve stdout for the result.
    output, sys.stdout = sys.stdout, sys.stderr
    if hasattr(cv2, 'setLogLevel'):
        cv2.setLogLevel(0)
    cv2.setNumThreads(1)
    frames = LatestFrame(source)
    for line in sys.stdin:
        try:
            verdict, frame, result = watch(frames, float(line.strip()))
            result["direction"] = verdict
            if verdict == "down":
                result["image"] = save_image(frame)
            frame = None
        except Exception as exc:
            logging.warning("Watch failed (%s)", type(exc).__name__)
            result = {"direction": "error", "error": type(exc).__name__}
        print(json.dumps(result), file=output, flush=True)


if __name__ == "__main__":
    main()
