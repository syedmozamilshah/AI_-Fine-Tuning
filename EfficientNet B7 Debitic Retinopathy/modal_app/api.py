import io
import os
from typing import Dict, Optional

import modal
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from torchvision import transforms

from model_def import EfficientNetB7Classifier, IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES

app = modal.App("dr-efficientnetb7-api")

# ----------------------------------------------------------------------------
# 1. Modal image: Python + PyTorch + FastAPI
# ----------------------------------------------------------------------------
image = (
    modal.Image.debian_slim()
    .pip_install(
        "torch",
        "torchvision",
        "fastapi",
        "python-multipart",
        "pillow",
        "modal",
    )
    .add_local_file(
        local_path="model_def.py",
        remote_path="/root/model_def.py"
    )
    .add_local_file(
        local_path="../MODELS/efficientnetb7_20.pt",
        remote_path="/root/MODELS/efficientnetb7_20.pt"
    )
)

# ----------------------------------------------------------------------------
# 2. Model loading
# ----------------------------------------------------------------------------
MODEL_PATH = "/root/MODELS/efficientnetb7_20.pt"


class Model:
    """Singleton to load model once per container."""
    def __init__(self):
        self.model = None
        self.device = None
    
    def load(self):
        if self.model is None:
            print("Loading model...")
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model = EfficientNetB7Classifier(num_classes=NUM_CLASSES)
            state_dict = torch.load(MODEL_PATH, map_location="cpu")
            self.model.load_state_dict(state_dict)
            self.model.eval()
            self.model = self.model.to(self.device)
            print(f"Model loaded on {self.device}")
        return self.model, self.device


model_singleton = Model()


# ----------------------------------------------------------------------------
# 3. FastAPI application
# ----------------------------------------------------------------------------
web_app = FastAPI(title="Diabetic Retinopathy EfficientNetB7 API (Modal)")

preprocess = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)

IDX_TO_LABEL: Dict[int, str] = {
    0: "No diabetic retinopathy",
    1: "Mild diabetic retinopathy",
    2: "Moderate diabetic retinopathy",
    3: "Severe diabetic retinopathy",
    4: "Proliferative diabetic retinopathy",
}


@web_app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Upload a fundus image and get diabetic retinopathy prediction."""

    if file.content_type is not None and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image.")

    # Load model (once per container)
    model, device = model_singleton.load()

    img_tensor = preprocess(image).unsqueeze(0)
    img_tensor = img_tensor.to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)[0]

    probs_list = probs.cpu().numpy().tolist()
    pred_idx = int(torch.argmax(probs).item())
    pred_label = IDX_TO_LABEL.get(pred_idx, str(pred_idx))

    return JSONResponse(
        {
            "predicted_class_index": pred_idx,
            "predicted_label": pred_label,
            "probabilities": {str(i): float(p) for i, p in enumerate(probs_list)},
        }
    )


@web_app.get("/")
async def root():
    return {"message": "Diabetic Retinopathy EfficientNetB7 API on Modal is running."}


# ----------------------------------------------------------------------------
# 4. Expose FastAPI app via Modal as a web endpoint
# ----------------------------------------------------------------------------
@app.function(image=image)
@modal.asgi_app()
def fastapi_app():
    return web_app
