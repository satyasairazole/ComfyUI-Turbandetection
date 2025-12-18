import torch
import cv2
from PIL import Image
import mediapipe as mp
import numpy as np
import torch.nn.functional as F

# =========================
# Globals
# =========================
_face_detection = None
_yolo_model = None
device = None

# OpenCLIP fallback
_model = None
_preprocess = None
_text_tokens = None
_tokenizer = None

LABELS = [
    "person wearing a Sikh turban covering all hair",
    "person wearing a hijab or headscarf covering hair and neck",
    "person with visible uncovered hair on head",
    "bald person with visible scalp and no head covering",
    "person wearing a hat or cap on head",
]

CLASS_NAMES = [
    "🧕 TURBAN",
    "🧣 HIJAB/SCARF",
    "💇 VISIBLE HAIR",
    "🧑 BALD / NO HEADWEAR",
    "🧢 HAT/CAP",
]

# =========================
# Init Models
# =========================
def init_models(use_yolo=True):
    global _face_detection, _yolo_model, device
    global _model, _preprocess, _text_tokens, _tokenizer

    if device is not None:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"

    mp_face_detection = mp.solutions.face_detection
    _face_detection = mp_face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.7,
    )

    if use_yolo:
        try:
            from ultralytics import YOLOWorld
            _yolo_model = YOLOWorld("yolov8s-worldv2.pt")
            _yolo_model.set_classes(LABELS)
            print("✅ YOLO-World loaded")
        except Exception as e:
            print(f"⚠️ YOLO-World failed: {e}")
            _yolo_model = None

    if _yolo_model is None:
        import open_clip
        _model, _, _preprocess = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="laion2b_s32b_b82k"
        )
        _tokenizer = open_clip.get_tokenizer("ViT-L-14")
        _model.to(device).eval()
        _text_tokens = _tokenizer(LABELS).to(device)
        print("✅ OpenCLIP fallback ready")

# =========================
# Crop Head
# =========================
def crop_head(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = _face_detection.process(img_rgb)
    h, w, _ = img_bgr.shape

    if results.detections:
        b = results.detections[0].location_data.relative_bounding_box
        x, y = int(b.xmin * w), int(b.ymin * h)
        bw, bh = int(b.width * w), int(b.height * h)
        top = max(0, y - int(bh * 2))
        bottom = min(h, y + bh + int(bh * 0.4))
        left = max(0, x - int(bw * 0.4))
        right = min(w, x + bw + int(bw * 0.4))
        if bottom > top and right > left:
            return img_bgr[top:bottom, left:right]

    return img_bgr[: int(h * 0.6), int(w * 0.15): int(w * 0.85)]

# =========================
# Node
# =========================
class TurbanDetectorNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "threshold": ("FLOAT", {
                    "default": 0.55, "min": 0.1, "max": 0.95, "step": 0.01
                }),
            },
            "optional": {
                "use_yolo": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("detected_text",)
    FUNCTION = "detect"
    CATEGORY = "SBCODE"
    OUTPUT_NODE = True

    def detect(self, image, threshold=0.55, use_yolo=True):
        init_models(use_yolo)

        # ---- SAFE ComfyUI IMAGE → numpy ----
        if image.ndim == 4:
            img = image[0]
        else:
            img = image

        img = img.detach().cpu().numpy()

        # Ensure HWC
        if img.shape[0] in (1, 3):  # CHW
            img = np.transpose(img, (1, 2, 0))

        # Drop extra channels if any
        if img.shape[-1] > 3:
            img = img[..., :3]

        img_np = (img * 255.0).clip(0, 255).astype(np.uint8)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        crop = crop_head(img_bgr)
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        # YOLO
        if use_yolo and _yolo_model is not None:
            r = _yolo_model(pil, conf=threshold, iou=0.45, verbose=False)[0]
            if r.boxes:
                i = int(torch.argmax(r.boxes.conf))
                cls = int(r.boxes.cls[i])
                return (f"{CLASS_NAMES[cls]} | Conf:{r.boxes.conf[i]:.3f}",)

        # OpenCLIP
        img_t = _preprocess(pil).unsqueeze(0).to(device)
        with torch.no_grad():
            img_f = F.normalize(_model.encode_image(img_t), dim=-1)
            txt_f = F.normalize(_model.encode_text(_text_tokens), dim=-1)
            probs = (img_f @ txt_f.T).softmax(dim=-1)[0].cpu().numpy()

        idx = int(np.argmax(probs))
        return (f"{CLASS_NAMES[idx]} | Scores:{np.round(probs, 2)}",)


NODE_CLASS_MAPPINGS = {
    "TurbanDetectorNode": TurbanDetectorNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TurbanDetectorNode": "🧕 Turban Detector (No CLIP Required)"
}
