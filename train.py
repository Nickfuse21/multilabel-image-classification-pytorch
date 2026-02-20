import torch
from torch.utils.data import DataLoader
from torchvision import transforms
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from dataset import MultiLabelDataset
from model import get_model


print("Training started...")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


dataset = MultiLabelDataset(
    image_folder="images",
    label_file="labels.txt",
    transform=transform
)

dataloader = DataLoader(dataset, batch_size=16, shuffle=True)


model = get_model()
model = model.to(device)

criterion = nn.BCEWithLogitsLoss(reduction="none")
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

num_epochs = 8
loss_history = []

for epoch in range(num_epochs):
    model.train()

    for images, labels, mask in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        mask = mask.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)
        loss = loss * mask
        loss = loss.mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())

    print(f"Epoch [{epoch+1}/{num_epochs}] Loss: {loss.item():.4f}")


torch.save(model.state_dict(), "model.pth")
print("Model saved as model.pth")


plt.plot(loss_history)
plt.xlabel("iteration_number")
plt.ylabel("training_loss")
plt.title("Aimonk_multilabel_problem")
plt.savefig("loss_plot.png")

print("Training completed successfully")