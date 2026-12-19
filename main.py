import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

weights = models.ResNet18_Weights.DEFAULT
transform = weights.transforms()

train_data = datasets.ImageFolder(
    root="TestingFolder/train",
    transform=transform
)

val_data = datasets.ImageFolder(
    root="TestingFolder/valid",
    transform=transform
)

test_data = datasets.ImageFolder(
    root="TestingFolder/test",
    transform=transform
)

train_loader = DataLoader(
    train_data, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_data, batch_size=32
)

test_loader = DataLoader(
    test_data, batch_size=32
)

assert train_data.class_to_idx == val_data.class_to_idx
assert train_data.class_to_idx == test_data.class_to_idx

model = models.resnet18(weights=weights)

# Freeze pretrained parameters
for param in model.parameters():
    param.requires_grad = False

# Replace the final layer
model.fc = nn.Linear(
    model.fc.in_features, len(train_data.classes)
)
model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.fc.parameters(),
    lr=0.001
)

epochs = 10

for epoch in range(epochs):

    model.eval()
    model.fc.train()

    running_loss = 0
    correct = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()

    accuracy = correct / len(train_data)
    avg_loss = running_loss / len(train_data)

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Loss: {avg_loss:.4f} | "
        f"Accuracy: {accuracy:.2%}"
    )

def evaluate(loader):

    model.eval()
    correct = 0
    total = 0

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return correct / total

print(f"Validation accuracy: {evaluate(val_loader):.2%}")
print(f"Testing accuracy: {evaluate(test_loader):.2%}")

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "classes": train_data.classes
    },
    "banana_model.pth"
)

