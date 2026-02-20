import torch
from torchvision import transforms
from PIL import Image
import sys

from model import get_model


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = get_model()
model.load_state_dict(torch.load("model.pth", map_location=device))
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

if len(sys.argv) < 2:
    print("Usage: python inference.py <image_path>")
    exit()

image_path = sys.argv[1]

image = Image.open(image_path).convert("RGB")
image = transform(image)
image = image.unsqueeze(0).to(device)

with torch.no_grad():
    output = model(image)
    probs = torch.sigmoid(output)
    preds = (probs > 0.5).int().cpu().numpy()[0]

attributes_present = [
    f"Attr{i+1}" for i, val in enumerate(preds) if val == 1
]

print("Attributes present:", attributes_present)