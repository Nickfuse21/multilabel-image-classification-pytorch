import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


class MultiLabelDataset(Dataset):
    def __init__(self, image_folder, label_file, transform=None):
        self.image_folder = image_folder
        self.data = pd.read_csv(label_file, sep=r"\s+", header=None)
        self.transform = transform

        print("Dataset loaded successfully")
        print("Total rows in labels file:", len(self.data))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_name = self.data.iloc[idx, 0]
        image_path = os.path.join(self.image_folder, image_name)

        # Skip missing images safely
        if not os.path.exists(image_path):
            return self.__getitem__((idx + 1) % len(self.data))

        image = Image.open(image_path).convert("RGB")

        labels = self.data.iloc[idx, 1:].values

        label_list = []
        mask_list = []

        for value in labels:
            if pd.isna(value):
                label_list.append(0)
                mask_list.append(0)
            else:
                label_list.append(int(value))
                mask_list.append(1)

        labels_tensor = torch.tensor(label_list, dtype=torch.float32)
        mask_tensor = torch.tensor(mask_list, dtype=torch.float32)

        if self.transform:
            image = self.transform(image)

        return image, labels_tensor, mask_tensor