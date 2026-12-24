"""Train a binary U-Net on paired raster imagery and forest masks."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import rasterio
from .geo import read_image
from .model import UNet
from .generate_demo_data import DEMO_DIR

CHECKPOINT = Path('artifacts/unet_forest.pt')


class PatchDataset(Dataset):
    """Sample deterministic spatially separated training and validation patches."""
    def __init__(self, directory: Path, validation: bool, patch: int = 64) -> None:
        self.patch = patch
        self.images, self.masks = [], []
        for date in ('t1', 't2'):
            image, profile, _ = read_image(directory / f'{date}.tif')
            with rasterio.open(directory / f'{date}_mask.tif') as src:
                if src.crs != profile['crs'] or src.transform != profile['transform']:
                    raise ValueError('Training mask must match image georeferencing')
                mask = src.read(1)
            if mask.shape != image.shape[-2:]:
                raise ValueError('Training mask shape must match image')
            self.images.append(image)
            self.masks.append((mask > 0).astype('float32'))
        width = self.images[0].shape[-1]
        split = int(width * .7)
        start, end = (split, width) if validation else (0, split)
        if end - start < patch or self.images[0].shape[-2] < patch:
            raise ValueError('Images are too small for spatial patch split')
        self.samples = [(i, y, x) for i in range(2)
                        for y in range(0, self.images[i].shape[-2]-patch+1, patch//2)
                        for x in range(start, end-patch+1, patch//2)]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        i, y, x = self.samples[index]
        p = self.patch
        return (torch.from_numpy(self.images[i][:, y:y+p, x:x+p].copy()),
                torch.from_numpy(self.masks[i][None, y:y+p, x:x+p].copy()))


def dice_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    probability = logits.sigmoid()
    dice = (2 * (probability * target).sum() + 1) / (probability.sum() + target.sum() + 1)
    return nn.functional.binary_cross_entropy_with_logits(logits, target) + 1 - dice


def train(epochs: int = 3, directory: Path = DEMO_DIR, checkpoint: Path = CHECKPOINT,
          channels: int | None = None) -> None:
    if epochs < 1:
        raise ValueError('epochs must be positive')
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    training = DataLoader(PatchDataset(directory, False), batch_size=8, shuffle=True)
    validation = DataLoader(PatchDataset(directory, True), batch_size=8)
    available = training.dataset[0][0].shape[0]
    channels = available if channels is None else channels
    if channels not in (3, 4) or channels > available:
        raise ValueError('Requested channels must be available in the training imagery')
    model = UNet(channels, base=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    best = -1.0
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        for image, target in training:
            optimizer.zero_grad()
            loss = dice_bce(model(image[:, :channels]), target)
            loss.backward()
            optimizer.step()
        model.eval()
        tp = fp = fn = 0
        with torch.no_grad():
            for image, target in validation:
                pred = model(image[:, :channels]).sigmoid() >= .5
                truth = target.bool()
                tp += int((pred & truth).sum())
                fp += int((pred & ~truth).sum())
                fn += int((~pred & truth).sum())
        iou = tp / max(1, tp + fp + fn)
        f1 = 2 * tp / max(1, 2*tp + fp + fn)
        print(f'Epoch {epoch+1}/{epochs}  IoU={iou:.3f}  F1={f1:.3f}')
        if iou > best:
            best = iou
            torch.save({'state_dict': model.state_dict(), 'in_channels': channels, 'base': 8}, checkpoint)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--data', type=Path, default=DEMO_DIR)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--channels', type=int, choices=(3, 4))
    args = parser.parse_args()
    train(args.epochs, args.data, args.checkpoint, args.channels)
