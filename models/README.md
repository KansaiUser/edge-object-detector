# models/

Exported model files live here. They are **not committed** to git.

From M1 on, `tools/export_model.py` (run on a PC) exports YOLO26 models, for example
`yolo26n-640.onnx` and `yolo26n-320.onnx`. Copy them to this folder on each machine that runs
the detector; the Docker deployment mounts it as a volume.

The YOLO26 weights are licensed by Ultralytics under AGPL-3.0.
