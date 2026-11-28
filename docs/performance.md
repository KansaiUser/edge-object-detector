# Performance

Measured with `edgedet bench` on the same 1280x720 test clip
(`tools/make_sample_video.py` from Ultralytics' `bus.jpg` and `zidane.jpg`), 300 frames after
10 warm-up inferences, FP32, ONNX Runtime CPU, default thread count. Times are per frame in
milliseconds (p50); `total` includes reading and decoding the video frame.

## PC: Intel Core i7-7700HQ (4 cores / 8 threads, 2017 laptop)

2026-11-28, edgedet 0.1.0, onnxruntime 1.32.0, OpenCV 5.1.0, Python 3.12.

| Model | Preprocess | Inference | Postprocess | Total | FPS |
|---|---|---|---|---|---|
| yolo26n-640 | 6.9 | 68.4 | 0.3 | 82.7 | 11.7 |
| yolo26n-320 | 1.0 | 14.0 | 0.3 | 20.4 | 47.4 |

320 px input makes inference about 5x faster (the model does 4x less work per frame), at
the cost of missing small or distant objects.

**Docker vs. native, and heat** (same day, later, laptop CPU at 84 °C after hours of tests):

| Model | Native inference p50 | Docker inference p50 | Native FPS | Docker FPS |
|---|---|---|---|---|
| yolo26n-640 | 87.0 | 89.6 | 9.4 | 9.0 |
| yolo26n-320 | 20.0 | 19.6 | 33.9 | 35.7 |

- The container adds **no measurable overhead**: native and Docker numbers taken at the same
  time match.
- **Heat matters more than anything else:** the same native benchmark was about 25 % slower
  than the morning's cool run (68 → 87 ms). Always record the CPU temperature with a result,
  and expect the same effect on a Raspberry Pi without good cooling.

**Live camera** (Logitech C920, 1280x720 MJPG, in Docker, 640 px model, warm CPU): about
8 fps; the camera delivers 30 fps, so about 3 of 4 frames are skipped (`dropped_frames`)
and the detector always processes the newest one.

## Raspberry Pi 4

Not measured yet (milestone M4).
