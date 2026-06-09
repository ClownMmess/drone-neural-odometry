import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from typing import List, Tuple

# ==========================================
# Configuration & Paths
# ==========================================
MODEL_PATH = Path("siamese_drone_nav_BEST.pth")
DRONE_DIR = Path("dataset_448_v4/drone")
SAT_DIR = Path("dataset_448_v4/satellite")

IMG_SIZE = 448
TEST_SAMPLES = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# Model Architecture
# ==========================================
class SiameseNetwork(nn.Module):
    """
    Siamese Network based on ResNet18 for cross-view image matching.
    Includes an MLP projection head and L2-normalization to prevent metric collapse.
    """
    def __init__(self) -> None:
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        num_ftrs = self.backbone.fc.in_features
        
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, 256)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        # Strict L2 normalization for robust embedding comparison
        out = F.normalize(out, p=2, dim=1)
        return out

# ==========================================
# Data Processing
# ==========================================
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def evaluate_model() -> None:
    """Runs the retrieval accuracy test on random drone-satellite image pairs."""
    print(f"[*] Initializing evaluation on device: {DEVICE}")
    
    model = SiameseNetwork().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()

    sat_files = sorted(list(SAT_DIR.glob("*.*")))
    drone_files = sorted(list(DRONE_DIR.glob("*.*")))

    if not sat_files or not drone_files:
        raise FileNotFoundError("Dataset directories are empty or missing.")

    # Step 1: Map Indexing (Extracting satellite embeddings)
    print(f"[*] Extracting embeddings for {len(sat_files)} satellite map tiles...")
    sat_embeddings_list: List[np.ndarray] = []

    with torch.no_grad():
        for sat_path in tqdm(sat_files, desc="Indexing Map"):
            img = Image.open(sat_path).convert("RGB")
            tensor = test_transform(img).unsqueeze(0).to(DEVICE)
            feat = model(tensor)
            sat_embeddings_list.append(feat.cpu().numpy())

    sat_embeddings = np.vstack(sat_embeddings_list)

    # Step 2: Testing Localization
    actual_samples = min(TEST_SAMPLES, len(drone_files))
    print(f"[*] Running Retrieval Task on {actual_samples} drone samples...")
    test_subset = random.sample(drone_files, actual_samples)

    top1_correct = 0
    top3_correct = 0
    top5_correct = 0

    with torch.no_grad():
        for drone_path in tqdm(test_subset, desc="Evaluating"):
            img = Image.open(drone_path).convert("RGB")
            tensor = test_transform(img).unsqueeze(0).to(DEVICE)
            drone_feat = model(tensor).cpu().numpy()

            # Calculate Euclidean distances
            diff = sat_embeddings - drone_feat
            distances = np.linalg.norm(diff, axis=1)

            # Get indices of the closest matches
            sorted_indices = np.argsort(distances)
            
            # Ground truth is assumed to be matched by filename
            drone_filename = drone_path.name
            top1_match = sat_files[sorted_indices[0]].name
            top3_matches = [sat_files[idx].name for idx in sorted_indices[:3]]
            top5_matches = [sat_files[idx].name for idx in sorted_indices[:5]]

            if top1_match == drone_filename:
                top1_correct += 1
            if drone_filename in top3_matches:
                top3_correct += 1
            if drone_filename in top5_matches:
                top5_correct += 1

    # Step 3: Metrics Calculation & Output
    acc_top1 = (top1_correct / actual_samples) * 100
    acc_top3 = (top3_correct / actual_samples) * 100
    acc_top5 = (top5_correct / actual_samples) * 100

    print("\n----------------------------------------")
    print(" EVALUATION METRICS (Retrieval Accuracy)")
    print("----------------------------------------")
    print(f" Total Samples Tested : {actual_samples}")
    print(f" Recall@1 (Exact)     : {acc_top1:.2f}%")
    print(f" Recall@3 (~30m err)  : {acc_top3:.2f}%")
    print(f" Recall@5 (~50m err)  : {acc_top5:.2f}%")
    print("----------------------------------------")

if __name__ == "__main__":
    evaluate_model()