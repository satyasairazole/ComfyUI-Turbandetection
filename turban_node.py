import torch
import numpy as np
from PIL import Image
import clip

class TurbanDetectionNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("result",)

    FUNCTION = "detect"
    CATEGORY = "Custom/Detection"

    def detect(self, image):
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load CLIP
        model, preprocess = clip.load("ViT-B/32", device=device)

        # Convert Comfy IMAGE → PIL
        img = image[0].cpu().numpy()
        img = (img * 255).astype(np.uint8)
        pil_image = Image.fromarray(img)

        image_input = preprocess(pil_image).unsqueeze(0).to(device)

        texts = [
            "a person wearing a turban or cap",
            "a person with visible hair only"
        ]
        text_tokens = clip.tokenize(texts).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image_input)
            text_features = model.encode_text(text_tokens)

            similarity = (image_features @ text_features.T).softmax(dim=-1)

        result_index = similarity.argmax().item()

        if result_index == 0:
            return ("Turban / Cap",)
        else:
            return ("Hair Only",)
