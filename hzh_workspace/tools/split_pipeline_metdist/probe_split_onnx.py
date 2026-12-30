import sys

import cv2
import numpy as np
import onnxruntime as ort

onnx_path, img_path = sys.argv[1], sys.argv[2]
sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
B, _, H, W = sess.get_inputs()[0].shape  # read the export's batch and input size (h, w) instead of assuming 640
im = cv2.imread(img_path)
h, w = im.shape[:2]
s = min(W / w, H / h)
rw, rh = int(w * s), int(h * s)
left = ((W - rw) // 2) // 4 * 4
top = ((H - rh) // 2) // 2 * 2
canvas = np.full((H, W, 3), 114, np.uint8)
canvas[top : top + rh, left : left + rw] = cv2.resize(im, (rw, rh), interpolation=cv2.INTER_LINEAR)
x = canvas[:, :, ::-1].astype(np.float32) / 255.0
x = np.ascontiguousarray(x.transpose(2, 0, 1))[None].repeat(B, 0)
print(f"input {H}x{W} batch {B}")
names = [o.name for o in sess.get_outputs()]
outs = sess.run(None, {sess.get_inputs()[0].name: x})
print("outputs:", names)
n_det = 3 * 3
for li in range(3):
    cls = outs[3 * li + 1][0]
    box = outs[3 * li][0]
    print(
        "level",
        li,
        "cls shape",
        cls.shape,
        f"cls0 max {cls[0].max():.4f}",
        f"cls1 max {cls[1].max():.4f}" if cls.shape[0] > 1 else "",
        f"| box max {box.max():.3f}",
        f"| score_sum max {outs[3 * li + 2][0].max():.4f}",
    )
top_score = max(outs[3 * li + 1][0].max() for li in range(3))
print("overall cls max", top_score)
if len(outs) > n_det:
    print(
        "extra maps:",
        names[n_det:],
        f"| first min/median/max {outs[n_det].min():.3f}/{np.median(outs[n_det]):.3f}/{outs[n_det].max():.3f} m",
    )
