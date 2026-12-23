import torch
from PIL import Image
from transformers import AutoImageProcessor, SiglipForImageClassification

MODEL_NAME = "prithivMLmods/deepfake-detector-model-v1"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Loading DeepGuard AI model...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

model = SiglipForImageClassification.from_pretrained(
    MODEL_NAME
)

model.to(DEVICE)
model.eval()

# Read actual model labels
id2label = model.config.id2label

fake_index = None
real_index = None

for index, label in id2label.items():

    label = label.lower()

    if "fake" in label:
        fake_index = int(index)

    elif "real" in label:
        real_index = int(index)

if fake_index is None or real_index is None:
    raise ValueError(
        f"Unable to identify Fake and Real labels: {id2label}"
    )

print("Model loaded successfully!")
print("Model labels:", id2label)


def detect_deepfake(image):

    image = image.convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )[0]

    fake_score = probabilities[fake_index].item() * 100
    real_score = probabilities[real_index].item() * 100

    prediction = (
        "Fake" if fake_score >= real_score else "Real"
    )

    confidence = max(fake_score, real_score)

    return {
        "prediction": prediction,
        "confidence": round(confidence, 2),
        "fake_score": round(fake_score, 2),
        "real_score": round(real_score, 2)
    }