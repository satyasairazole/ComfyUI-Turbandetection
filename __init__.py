import torch
import cv2
from PIL import Image
import mediapipe as mp
import numpy as np
import os

# Global initialization
_model = None
_preprocess = None
_text_tokens = None
_face_detection = None
device = None
LABELS = [
    "a photo of a person wearing a traditional Sikh turban",
    "a photo of a person wearing a hijab or headscarf covering the hair",
    "a photo of a person with visible uncovered hair on their head",
    "a photo of a bald person or shaved head with no hair",
    "a photo of a person wearing a hat or cap"
]

def init_models():
    global _model, _preprocess, _text_tokens, _face_detection, device
    if _model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # ✅ YOUR ORIGINAL CLIP (open_clip)
        try:
            import open_clip
            _model, _, _preprocess = open_clip.create_model_and_transforms('ViT-L-14', pretrained='laion2b_s32b_b82k')
            _model = _model.to(device)
            tokenizer = open_clip.get_tokenizer('ViT-L-14')
        except:
            import open_clip
            _model, _, _preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion400m_e32')
            _model = _model.to(device)
            tokenizer = open_clip.get_tokenizer('ViT-B-32')
        
        _text_tokens = tokenizer(LABELS).to(device)
        
        # ✅ YOUR ORIGINAL MEDIAPIPE SETTINGS
        mp_face_detection = mp.solutions.face_detection
        _face_detection = mp_face_detection.FaceDetection(
            model_selection=1,  # YOUR SETTING
            min_detection_confidence=0.5  # YOUR SETTING
        )
        print("✅ MediaPipe + CLIP loaded")

def crop_head_region_mediapipe(img_bgr):
    """YOUR EXACT MediaPipe logic"""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = _face_detection.process(img_rgb)

    if not results.detections:
        return None

    h, w, _ = img_bgr.shape
    detection = results.detections[0]
    bbox = detection.location_data.relative_bounding_box

    # ✅ YOUR EXACT EXPANSION
    x_min = int(bbox.xmin * w)
    y_min = int(bbox.ymin * h)
    width = int(bbox.width * w)
    height = int(bbox.height * h)

    expand_top = int(height * 1.8)  # YOUR SETTING
    expand_sides = int(width * 0.3)  # YOUR SETTING

    top = max(0, y_min - expand_top)
    bottom = min(h, y_min + height + int(height * 0.4))
    left = max(0, x_min - expand_sides)
    right = min(w, x_min + width + expand_sides)

    return img_bgr[top:bottom, left:right]

class TurbanDetectorNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "turban_threshold": ("FLOAT", {"default": 0.40, "min": 0.1, "max": 0.9, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("STRING",)
    FUNCTION = "detect_headwear"
    CATEGORY = "SBCODE"
    OUTPUT_NODE = True

    def detect_headwear(self, image, turban_threshold=0.40):
        try:
            init_models()
            
            # ComfyUI tensor → OpenCV (FIXED format)
            if len(image.shape) == 4:
                img_tensor = image[0].cpu().numpy().transpose(1,2,0)[0]  # BCHW → HWC
            else:
                img_tensor = image.cpu().numpy().transpose(1,2,0)  # CHW → HWC
                
            img_np = (img_tensor * 255).astype(np.uint8)
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            
            # ✅ YOUR PERFECT MEDIAPIPE
            head_crop = crop_head_region_mediapipe(img_bgr)
            
            # Fallback to center crop
            if head_crop is None:
                h, w = img_bgr.shape[:2]
                head_crop = img_bgr[0:int(h*0.45), int(w*0.25):int(w*0.75)]
            
            # YOUR EXACT CLIP pipeline
            img_rgb = cv2.cvtColor(head_crop, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(img_rgb)
            image_input = _preprocess(pil_image).unsqueeze(0).to(device)

            with torch.no_grad():
                image_features = _model.encode_image(image_input)
                text_features = _model.encode_text(_text_tokens)
                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)
                similarity = (image_features @ text_features.T).softmax(dim=-1)  # NO scaling
                probs = similarity[0].cpu().numpy()

            p_turban, p_hijab, p_hair, p_bald, p_hat = probs

            # YOUR EXACT DECISION LOGIC
            if p_turban > turban_threshold:
                result = "🧕 TURBAN"
            elif p_hijab > turban_threshold:
                result = "🧣 HIJAB/SCARF"
            elif p_hat > turban_threshold:
                result = "🧢 HAT/CAP"
            elif p_hair > 0.35:
                result = "💇 VISIBLE HAIR"
            elif p_bald > 0.35:
                result = "🧑 BALD/NO HAIR"
            else:
                result = LABELS[np.argmax(probs)].replace("a photo of a person ", "").upper()

            debug_info = f" | T:{p_turban:.3f} H:{p_hair:.3f}"
            return (f"{result}{debug_info}",)
            
        except Exception as e:
            return (f"❌ Error: {str(e)}",)

NODE_CLASS_MAPPINGS = {"TurbanDetectorNode": TurbanDetectorNode}
NODE_DISPLAY_NAME_MAPPINGS = {"TurbanDetectorNode": "🧕 MediaPipe Turban Detector"}
