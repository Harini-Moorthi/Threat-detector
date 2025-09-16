# detection/utils.py

import torch
from torchvision import models, transforms
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
def load_model():
    model = models.mobilenet_v2(pretrained=False)
    model.classifier[1] = torch.nn.Linear(model.last_channel, 2)  # 2 classes: knife, normal
    model.load_state_dict(torch.load("detection/Model/knife_classifier.pth", map_location=device))
    model.eval()
    return model.to(device)

# Image transformation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Predict
def predict_image(image_path):
    model = load_model()
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)

    return "Knife Detected" if predicted.item() == 1 else "Normal"
