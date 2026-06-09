import argparse
import logging
from pathlib import Path
from typing import Tuple, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

# ==========================================
# Logging Configuration
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("Trainer")


# ==========================================
# Dataset Definition
# ==========================================
class CrossViewDataset(Dataset):
    """
    Custom Dataset for loading paired Drone (Query) and Satellite (Reference) images.
    Expects strictly aligned filenames in respective subdirectories.
    """

    def __init__(self, root_dir: Path, transform: Optional[Callable] = None):
        self.drone_dir = root_dir / "drone"
        self.sat_dir = root_dir / "satellite"

        if not self.drone_dir.exists() or not self.sat_dir.exists():
            raise FileNotFoundError(f"Missing subdirectories in {root_dir}")

        self.filenames = sorted([f.name for f in self.drone_dir.iterdir() if f.is_file()])
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        fname = self.filenames[idx]
        img_drone = Image.open(self.drone_dir / fname).convert("RGB")
        img_sat = Image.open(self.sat_dir / fname).convert("RGB")

        if self.transform:
            img_drone = self.transform(img_drone)
            img_sat = self.transform(img_sat)

        return img_drone, img_sat, idx


# ==========================================
# Model Architecture
# ==========================================
class SiameseMobileNetV2(nn.Module):
    """
    Siamese architecture using MobileNetV2 backbone.
    Optimized for edge-device inference with a projection head for metric learning.
    """

    def __init__(self) -> None:
        super().__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT
        self.backbone = models.mobilenet_v2(weights=weights)

        num_ftrs = self.backbone.classifier[1].in_features

        self.backbone.classifier = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, 256)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        # Strict L2 normalization prevents metric collapse in Triplet Loss
        return F.normalize(out, p=2, dim=1)


# ==========================================
# Loss Function
# ==========================================
class BatchHardTripletLoss(nn.Module):
    """
    Computes Triplet Margin Loss dynamically by finding the hardest negative
    sample within the current mini-batch.
    """

    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Compute pairwise L2 distance matrix
        dist_matrix = torch.cdist(anchor, positive, p=2)
        batch_size = anchor.size(0)

        # Distances to corresponding positive patches (diagonal)
        pos_dist = torch.diag(dist_matrix)

        # Mask out positive samples to find the hardest negative (minimum distance)
        device = anchor.device
        mask_invalid_negs = torch.eye(batch_size).to(device)
        dist_matrix_masked = dist_matrix + mask_invalid_negs * 1e6
        hardest_neg_dist, _ = torch.min(dist_matrix_masked, dim=1)

        # Compute Triplet Loss
        tl_loss = F.relu(pos_dist - hardest_neg_dist + self.margin)

        # Filter out trivial triplets to prevent gradient dilution
        active_triplets = tl_loss > 1e-6
        if active_triplets.sum() == 0:
            return torch.mean(tl_loss)

        return torch.mean(tl_loss[active_triplets])


# ==========================================
# Training Utilities
# ==========================================
def freeze_batch_norm(module: nn.Module) -> None:
    """
    Forces BatchNorm layers into evaluation mode.
    Crucial for small batch sizes (e.g., <= 4) to prevent unstable running stats.
    """
    if isinstance(module, nn.modules.batchnorm._BatchNorm):
        module.eval()


# ==========================================
# Main Training Loop
# ==========================================
def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Initialized training on device: {device} | Batch Size: {args.batch_size}")

    train_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomRotation(180),
        transforms.RandomResizedCrop(args.img_size, scale=(0.8, 1.0)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = CrossViewDataset(args.data_dir, transform=train_transform)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)

    logger.info(f"Dataset loaded. Total image pairs: {len(dataset)}")

    model = SiameseMobileNetV2().to(device)
    criterion = BatchHardTripletLoss(margin=args.margin)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_loss = float('inf')

    logger.info("Starting Triplet Learning Phase...")

    for epoch in range(args.epochs):
        model.train()

        # Apply BatchNorm freeze every epoch (since model.train() unfreezes them)
        model.apply(freeze_batch_norm)

        epoch_loss = 0.0

        for img_drone, img_sat, labels in dataloader:
            img_drone, img_sat, labels = img_drone.to(device), img_sat.to(device), labels.to(device)

            optimizer.zero_grad()

            feat_drone = model(img_drone)
            feat_sat = model(img_sat)

            loss = criterion(feat_drone, feat_sat, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        scheduler.step(avg_loss)

        logger.info(f"Epoch [{epoch + 1:02d}/{args.epochs}] - Triplet Loss: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), str(args.output_model))
            logger.info(f"--> New best model saved to {args.output_model}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Siamese MobileNetV2 with Batch Hard Triplet Loss")
    parser.add_argument("--data_dir", type=Path, default=Path("dataset_448_v4"), help="Path to paired dataset")
    parser.add_argument("--output_model", type=Path, default=Path("siamese_mobilenet_v2_best.pth"),
                        help="Output path for weights")
    parser.add_argument("--batch_size", type=int, default=4, help="Training batch size")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--margin", type=float, default=1.0, help="Margin for Triplet Loss")
    parser.add_argument("--img_size", type=int, default=448, help="Input resolution")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader worker count")

    args = parser.parse_args()
    train(args)