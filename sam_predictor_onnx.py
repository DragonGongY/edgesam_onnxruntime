import cv2
import numpy as np
import onnxruntime as ort


class SamPredictorONNXCV2:
    IMG_SIZE = 1024
    pixel_mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    pixel_std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def __init__(self, encoder_path, decoder_path):
        self.encoder = ort.InferenceSession(encoder_path)
        self.decoder = ort.InferenceSession(decoder_path)

        if "CUDAExecutionProvider" in ort.get_available_providers():
            self.encoder.set_providers(["CUDAExecutionProvider"])
            self.decoder.set_providers(["CUDAExecutionProvider"])

        self.reset()

    def reset(self):
        self.features = None
        self.orig_h = None
        self.orig_w = None
        self.scale = None

    # ------------------------------------------------
    # Image → Encoder
    # ------------------------------------------------
    def set_image(self, image_bgr: np.ndarray):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        self.orig_h, self.orig_w = image_rgb.shape[:2]

        self.scale = self.IMG_SIZE / max(self.orig_h, self.orig_w)
        new_h = int(round(self.orig_h * self.scale))
        new_w = int(round(self.orig_w * self.scale))

        resized = cv2.resize(image_rgb, (new_w, new_h))

        padded = np.zeros((self.IMG_SIZE, self.IMG_SIZE, 3), dtype=np.float32)
        padded[:new_h, :new_w] = resized

        padded = (padded - self.pixel_mean) / self.pixel_std
        padded = padded.transpose(2, 0, 1)[None].astype(np.float32)

        self.features = self.encoder.run(
            None, {"image": padded}
        )[0]

        return self.features

    # ------------------------------------------------
    # Prompt scaling
    # ------------------------------------------------
    def _scale_coords(self, coords):
        coords = coords.astype(np.float32)
        coords[..., 0] *= self.scale
        coords[..., 1] *= self.scale
        return coords

    # ------------------------------------------------
    # Decoder (point / box)
    # ------------------------------------------------
    def predict(self, point_coords, point_labels):
        """
        point_coords: [1, N, 2] (original image coords)
        point_labels: [1, N]
        """
        point_coords = self._scale_coords(point_coords)

        scores, low_res_masks = self.decoder.run(
            None,
            {
                "image_embeddings": self.features,
                "point_coords": point_coords.astype(np.float32),
                "point_labels": point_labels.astype(np.float32),
            }
        )

        masks = self.postprocess_masks(low_res_masks)
        return masks, scores

    def predict_with_box(self, box):
        """
        box: [x1, y1, x2, y2] in original image coords
        """
        point_coords = np.array(
            [[[box[0], box[1]], [box[2], box[3]]]],
            dtype=np.float32
        )
        point_labels = np.array([[2, 3]], dtype=np.float32)
        return self.predict(point_coords, point_labels)

    # ------------------------------------------------
    # Mask postprocess
    # ------------------------------------------------
    def postprocess_masks(self, low_res_mask):
        """
        low_res_mask: [1, 1, 256, 256]
        """
        mask = low_res_mask[0, 0]

        mask = cv2.resize(mask, (self.IMG_SIZE, self.IMG_SIZE))
        mask = mask[:int(self.orig_h * self.scale),
                    :int(self.orig_w * self.scale)]

        mask = cv2.resize(mask, (self.orig_w, self.orig_h))
        return mask > 0.0
