import os
import numpy as np
import torch
import torch.utils.data as Data
from PIL import Image
import random



class RoadDamageDataset(Data.Dataset):
    def __init__(self, path, augment=False):
        self.path = path
        self.augment = augment
        self.class_names = sorted(os.listdir(path))

        self.image_paths = []
        self.labels = []

        for label, class_name in enumerate(self.class_names):
            class_dir = os.path.join(path, class_name)
            for file_name in sorted(os.listdir(class_dir)):
                self.image_paths.append(os.path.join(class_dir, file_name))
                self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # load image as RGB -> numpy (128, 128, 3), values 0..255
        image = Image.open(self.image_paths[idx]).convert("RGB")
        image = np.array(image, dtype=np.float32)

        # data augmentation (train only)
        if self.augment:
            image = self._augment(image)

        # normalize to [-1, 1]
        image = self._normalize(image)

        # (H, W, C) -> (C, H, W) and convert to tensor
        image = image.transpose(2, 0, 1)
        image = torch.from_numpy(np.ascontiguousarray(image))

        label = self.labels[idx]
        return image, label

    def _augment(self, image):
        # horizontal flip (left <-> right): orientation of the crack is kept
        if random.random() < 0.5:
            image = np.flip(image, axis=1)

        # vertical flip (top <-> bottom): orientation of the crack is kept
        if random.random() < 0.5:
            image = np.flip(image, axis=0)

        # brightness and contrast jitter
        contrast = random.uniform(0.8, 1.2)
        brightness = random.uniform(-20, 20)
        image = image * contrast + brightness
        image = np.clip(image, 0, 255)

        # NO 90° rotation: it would turn a longitudinal crack into a transverse one
        return image

    def _normalize(self, image):
        image = image / 255.0          
        image = (image - 0.5) / 0.5   
        return image


def create_dataloader(data_path, batch_size=128, shuffle=True, num_workers=2, augment=False):
    dataset = RoadDamageDataset(data_path, augment=augment)
    loader = Data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
    return loader