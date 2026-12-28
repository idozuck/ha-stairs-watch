# Stairs Watch

Home Assistant add-on for a camera at the bottom of a staircase. It keeps the camera's
substream open (about 2 s to open, so it is not reopened per trigger) and starts
watching as soon as it receives an MQTT message on `stairs_watch/trigger`. It then
watches for `window` seconds and publishes JSON on `stairs_watch/result`.

`direction` is `down`, `up`, `unclear`, `nobody`, `camera_error` or `error`. For `down` the
message also has `image`, a path under `/media/local/stairs-watch/`.

Person detection uses NanoDet from OpenCV Zoo (Apache 2.0). Images are built by GitHub
Actions, so the Raspberry Pi only downloads them.
