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
    from detector import PersonDetector
    from direction import DirectionTracker

TRIGGER, RESULT, STATUS = "stairs_watch/trigger", "stairs_watch/result", "stairs_watch/status"
MEDIA = Path("/media/stairs-watch")
KEEP_IMAGES = 50
MAX_TRIGGER_AGE = 5
MIN_MOVED = 0.05
RECONNECT = 5
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")


class LatestFrame:
    """Keep the stream open all the time and hold the newest frame.

    Opening the camera costs about 2 s, so it is opened once instead of on every
    trigger. `older` is a frame from up to about half a second ago, for the motion check.
    """

    def __init__(self, source):
        self.source, self.frame, self.older, self.number, self.failed = source, None, None, 0, False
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
                        if self.number % 8 == 0:
                            self.older = self.frame
                        self.frame, self.number, self.failed = frame, self.number + 1, False
                        self.ready.notify_all()
            finally:
                capture.release()
                with self.ready:
                    self.failed, self.frame, self.older = True, None, None
                    self.ready.notify_all()
            if self.stopping.is_set():
                break
            logging.warning("Camera stream lost. Retrying in %s s.", RECONNECT)
            self.stopping.wait(RECONNECT)

    def next(self, after, timeout):
        with self.ready:
            self.ready.wait_for(lambda: self.number > after, timeout)
            return (self.number, self.frame) if self.number > after else (after, None)

    def close(self):
        self.stopping.set()
        self.thread.join(8)


class Motion:
    """How much of a box changed since the previous analysed frame."""

    def __init__(self):
        self.previous = self.mask = None

    def update(self, frame):
        gray = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA),
                                             cv2.COLOR_BGR2GRAY), (5, 5), 0)
        previous, self.previous = self.previous, gray
        self.mask = None if previous is None else cv2.absdiff(gray, previous) > 14
        # A light or the infrared filter switching changes nearly everything at once.
        if self.mask is not None and self.mask.mean() > 0.6:
            self.mask = None

    def moved(self, box):
        """Fraction that changed in the middle half of the box's width.

        The middle is used so someone passing beside furniture does not count for it.
        """
        if self.mask is None:
            return 0.0
        _, x1, y1, x2, y2 = box
        h, w = self.mask.shape
        quarter = (x2 - x1) / 4
        left, right = int((x1 + quarter) * w), int(np.ceil((x2 - quarter) * w))
        inside = self.mask[int(y1 * h):int(np.ceil(y2 * h)), left:right]
        return float(inside.mean()) if inside.size else 0.0


def watch(frames, detector, window, extra, clock=time.monotonic, motion=None):
    """Return (verdict, frame to show, details)."""
    tracker, shown, number = DirectionTracker(), None, 0
    motion, ignored = motion or Motion(), 0
    started = clock()
    if getattr(frames, "older", None) is not None:
        motion.update(frames.older)  # So the very first frame can already count as moving.
    first_frame = last_seen = None
    verdict, checks = None, 0
    skipped, inference_s, first_person = 0, 0.0, None
    while verdict is None:
        number, frame = frames.next(number, 7 if first_frame is None else 4)
        now = clock()
        if frame is None:
            break
        if first_frame is None:
            first_frame = now
        motion.update(frame)
        # With an empty/invalid motion mask every box would be rejected.
        # Retain the window checks below even on a completely still stream.
        if isinstance(motion, Motion) and (motion.mask is None or not motion.mask.any()):
            skipped += 1
            found = []
        else:
            before = clock()
            found = detector(frame)
            inference_s += clock() - before
        # Furniture can look like a person in the dark, but it does not move.
        people = [p for p in found if motion.moved(p) >= MIN_MOVED]
        ignored += len(found) - len(people)
        checks += 1
        if people:
            _, _, top, _, bottom = max(people, key=lambda p: p[0])
            if first_person is None:
                first_person = round(clock() - started, 3)
            last_seen, shown = now, frame
            verdict = tracker.add(bottom - top)
        elapsed = clock() - first_frame
        in_view = last_seen is not None and clock() - last_seen < 2
        if verdict is None and elapsed >= window and not (in_view and elapsed < window + extra):
            break
    if first_frame is None:
        return "camera_error", None, {"checks": 0}
    details = {"inference_s": round(inference_s, 3), "first_person_s": first_person,
               "skipped": skipped, "checks": checks - skipped, "heights": tracker.heights, "ignored_static": ignored,
               "first_frame_s": round(first_frame - started, 1), "total_s": round(clock() - started, 1)}
    return verdict or tracker.finish(), shown, details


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
            received = triggers.get(timeout=15 if child else None)
        except queue.Empty:
            close_worker(child)
            child = None
            logging.info("Idle. Released camera and model.")
            continue
        if time.monotonic() - received > MAX_TRIGGER_AGE:
            continue
        try:
            if child is None or child.poll() is not None:
                child = subprocess.Popen([sys.executable, "-u", __file__, "--worker"],
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            timer = threading.Timer(options["window"] + options["extra"] + 20, child.kill)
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
    # Reserve stdout for the result, including when the model falls back.
    output, sys.stdout = sys.stdout, sys.stderr
    if hasattr(cv2, 'setLogLevel'):
        cv2.setLogLevel(0)
    cv2.setNumThreads(2)
    frames = LatestFrame(source)
    detector = None

    def detect(frame):
        nonlocal detector
        if detector is None:
            detector = PersonDetector(Path(__file__).with_name("nanodet.onnx"), options["threshold"])
        return detector(frame)

    for line in sys.stdin:
        try:
            verdict, frame, result = watch(frames, detect, options["window"], options["extra"])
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
