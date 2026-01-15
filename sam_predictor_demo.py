import cv2
import numpy as np
from sam_predictor_onnx import SamPredictorONNXCV2

ENCODER = "weights/edge_sam_3x_encoder.onnx"
DECODER = "weights/edge_sam_3x_decoder.onnx"

predictor = SamPredictorONNXCV2(ENCODER, DECODER)

img = cv2.imread("/mnt/c/workspace/py_projs/edgesam_onnx/frame_current_240_total_frames_53153.jpg")
assert img is not None

predictor.set_image(img)

# -----------------------------
# Prompt state
# -----------------------------
mode = "point"   # "point" | "box"
points = []
labels = []
box = None
mask = None

# -----------------------------
# Utils
# -----------------------------
def draw_mask(image, mask):
    if mask is None:
        return image
    image = image.copy()
    color = np.array([0, 255, 0], dtype=np.uint8)
    image[mask] = image[mask] * 0.5 + color * 0.5
    return image

def draw_prompts(image):
    image = image.copy()
    if mode == "point":
        for (x, y), l in zip(points, labels):
            color = (0, 255, 0) if l == 1 else (0, 0, 255)
            cv2.circle(image, (x, y), 5, color, -1)
    elif mode == "box" and box is not None:
        x1, y1, x2, y2 = box
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)
    return image

# -----------------------------
# Mouse callback (point mode only)
# -----------------------------
def mouse_cb(event, x, y, flags, param):
    global mask
    if mode != "point":
        return

    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])
        labels.append(1)
        mask = run_predict()

    elif event == cv2.EVENT_RBUTTONDOWN:
        points.append([x, y])
        labels.append(0)
        mask = run_predict()

# -----------------------------
# Run prediction
# -----------------------------
def run_predict():
    if mode == "point":
        if len(points) == 0:
            return None
        masks, scores = predictor.predict(
            np.array(points)[None],
            np.array(labels)[None]
        )
        return masks

    if mode == "box":
        if box is None:
            return None
        masks, scores = predictor.predict_with_box(box)
        return masks

    return None

# -----------------------------
# UI loop
# -----------------------------
cv2.namedWindow("EdgeSAM", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("EdgeSAM", mouse_cb)

print("Controls:")
print("  p : point mode")
print("  b : box mode")
print("  left click  : positive point")
print("  right click : negative point")
print("  c : clear")
print("  q : quit")

while True:
    vis = img.copy()
    vis = draw_prompts(vis)
    vis = draw_mask(vis, mask)

    cv2.imshow("EdgeSAM", vis)
    key = cv2.waitKey(10) & 0xFF

    if key == ord('p'):
        mode = "point"
        box = None
        mask = None
        print("→ Point mode")

    elif key == ord('b'):
        mode = "box"
        points.clear()
        labels.clear()
        mask = None
        print("→ Box mode")

        roi = cv2.selectROI(
            "EdgeSAM",
            img,
            fromCenter=False,
            showCrosshair=True
        )
        if roi[2] > 0 and roi[3] > 0:
            x, y, w, h = roi
            box = [x, y, x + w, y + h]
            mask = run_predict()

    elif key == ord('c'):
        points.clear()
        labels.clear()
        box = None
        mask = None
        print("→ Clear prompts")

    elif key == ord('q'):
        break

cv2.destroyAllWindows()
