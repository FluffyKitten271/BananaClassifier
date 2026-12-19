import torch
from torch import nn
from torchvision import models
from PIL import Image

weights = models.ResNet18_Weights.DEFAULT
transform = weights.transforms()

checkpoint = torch.load(
    "banana_model.pth",
    map_location="cpu",
    weights_only=True
)

classes = checkpoint["classes"]

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features, len(classes)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

image = Image.open("banana.jpg").convert("RGB")

image = transform(image).unsqueeze(0)

with torch.inference_mode():

    outputs = model(image)

    probabilities = torch.softmax(outputs, dim=1)

    prediction = probabilities.argmax(dim=1).item()

print(classes[prediction])
print(probabilities[0][prediction].item())