import argparse
import logging
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

# ==========================================
# Logging Configuration
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("GradCAM")


# ==========================================
# Model Architecture (Must match training)
# ==========================================
class SiameseMobileNetV2GradCAM(nn.Module):
    """
    MobileNetV2 architecture wrapper modified to extract gradients and
    activations for Grad-CAM visualization.
    """

    def __init__(self) -> None:
        super().__init__()
        self.backbone = models.mobilenet_v2(weights=None)
        num_ftrs = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, 256)
        )

        # Placeholders for Grad-CAM data
        self.gradients = None
        self.activations = None

    def activations_hook(self, grad: torch.Tensor) -> None:
        """Hook to capture the gradients during backpropagation."""
        self.gradients = grad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Forward pass through the feature extractor
        x = self.backbone.features(x)

        # Register hook on the last convolutional layer output
        if x.requires_grad:
            x.register_hook(self.activations_hook)
        self.activations = x

        # Forward pass through the classifier
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.backbone.classifier(x)

        return F.normalize(x, p=2, dim=1)


# ==========================================
# Grad-CAM Generator
# ==========================================
def generate_heatmap(
        model_path: Path,
        image_path: Path,
        output_path: Path,
        img_size: int = 448
) -> None:
    """
    Generates a Grad-CAM heatmap overlaid on the original image
    to visualize the network's spatial attention.
    """
    logger.info(f"Initializing Grad-CAM analysis for: {image_path.name}")

    device = torch.device("cpu")  # Grad-CAM is lightweight, CPU is fine
    model = SiameseMobileNetV2GradCAM()

    try:
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        logger.info("Model weights loaded successfully.")
    except FileNotFoundError:
        logger.error(f"Weights file not found at {model_path}.")
        return

    # Set to train mode specifically because eval() disables gradient tracking
    # which is strictly required for Grad-CAM backward hooks.
    model.train()

    # 1. Load and Transform Image
    try:
        img_pil = Image.open(image_path).convert("RGB")
    except Exception as e:
        logger.error(f"Failed to load image: {e}")
        return

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    img_tensor = transform(img_pil).unsqueeze(0).to(device)
    img_tensor.requires_grad = True

    # 2. Forward Pass & Target Selection
    output = model(img_tensor)

    # We want to see what features contributed to the most activated vector component
    target_idx = output.argmax()
    logger.info(f"Maximizing activation for latent dimension index: {target_idx.item()}")

    model.zero_grad()
    output[0, target_idx].backward()

    # 3. Compute Heatmap (Grad-CAM Logic)
    gradients = model.gradients
    activations = model.activations.detach()

    # Global average pooling on the gradients
    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])

    # Weight the channels by corresponding gradients
    for i in range(activations.shape[1]):
        activations[:, i, :, :] *= pooled_gradients[i]

    # Average the channels of the activations
    heatmap = torch.mean(activations, dim=1).squeeze()

    # ReLU on the heatmap (we only care about features that have a positive influence)
    heatmap = np.maximum(heatmap.numpy(), 0)

    # Normalize between 0 and 1
    if np.max(heatmap) == 0:
        logger.warning("Heatmap max is 0. Network might be suffering from dead activations.")
    else:
        heatmap /= np.max(heatmap)

    # 4. OpenCV Overlay
    original_img = cv2.imread(str(image_path))
    if original_img is None:
        logger.error("OpenCV failed to read the original image.")
        return

    img_resized = cv2.resize(original_img, (img_size, img_size))

    # Convert normalized heatmap to RGB colormap (JET)
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.resize(heatmap_color, (img_size, img_size))

    # Blend original image and heatmap
    alpha = 0.6  # Original image opacity
    beta = 0.4  # Heatmap opacity
    result = cv2.addWeighted(img_resized, alpha, heatmap_color, beta, 0)

    # Save artifact
    cv2.imwrite(str(output_path), result)
    logger.info(f"Success! Attention map saved to: {output_path.absolute()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Grad-CAM Attention Maps for UAV CVGL")
    parser.add_argument("--model", type=Path, default=Path("siamese_mobilenet_v2_best.pth"),
                        help="Path to trained model weights")
    parser.add_argument("--image", type=Path, default=Path("dataset_448_v4/drone/m1_pair_00001.jpg"),
                        help="Path to test image")
    parser.add_argument("--output", type=Path, default=Path("attention_map.jpg"),
                        help="Output path for the heatmap image")
    parser.add_argument("--img_size", type=int, default=448, help="Resolution expected by the model")

    args = parser.parse_args()

    generate_heatmap(
        model_path=args.model,
        image_path=args.image,
        output_path=args.output,
        img_size=args.img_size
    )