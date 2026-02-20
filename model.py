import torch.nn as nn
import torchvision.models as models


def get_model():
    model = models.resnet18(pretrained=True)

    # Freeze backbone layers
    for param in model.parameters():
        param.requires_grad = False

    # Replace final fully connected layer
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 4)

    return model