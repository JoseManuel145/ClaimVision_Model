from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms


class ClaimDataset(Dataset):
    def __init__(self, csv_path, images_dir, transform=None):
        self.df = pd.read_csv(csv_path)
        self.images_dir = Path(images_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.images_dir / row["filename"]
        image = Image.open(img_path).convert("RGB")
        label = int(row["label"])
        if self.transform:
            image = self.transform(image)
        return image, label, row["filename"]


def get_transforms(img_size=224, augment_cfg=None):
    base = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ]
    train_augs = []
    if augment_cfg:
        aug_list = []
        if augment_cfg.get("hflip"):
            aug_list.append(transforms.RandomHorizontalFlip())
        rot = augment_cfg.get("rotation", 0)
        if rot:
            aug_list.append(transforms.RandomRotation(rot))
        brightness = augment_cfg.get("brightness", 0)
        contrast = augment_cfg.get("contrast", 0)
        if brightness or contrast:
            aug_list.append(
                transforms.ColorJitter(brightness=brightness, contrast=contrast)
            )
        if aug_list:
            train_augs = aug_list

    train_transform = transforms.Compose(train_augs + base)
    val_transform = transforms.Compose(base)
    return train_transform, val_transform


def build_dataloaders(cfg):
    train_transform, val_transform = get_transforms(
        cfg.data["img_size"], cfg.augmentation
    )
    dataset = ClaimDataset(cfg.data["csv_path"], cfg.data["images_dir"])
    val_size = int(len(dataset) * cfg.data["val_split"])
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    train_ds.dataset.transform = train_transform
    val_ds.dataset.transform = val_transform

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.data["batch_size"],
        shuffle=True,
        num_workers=cfg.data["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.data["batch_size"],
        shuffle=False,
        num_workers=cfg.data["num_workers"],
        pin_memory=True,
    )
    return train_loader, val_loader


def build_full_loader(cfg):
    _, val_transform = get_transforms(cfg.data["img_size"])
    dataset = ClaimDataset(cfg.data["csv_path"], cfg.data["images_dir"], val_transform)
    return DataLoader(
        dataset,
        batch_size=cfg.data["batch_size"],
        shuffle=False,
        num_workers=cfg.data["num_workers"],
        pin_memory=True,
    )
