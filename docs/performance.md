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

## Raspberry Pi 4

Not measured yet (milestone M4).
