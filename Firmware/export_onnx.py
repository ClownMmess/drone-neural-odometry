import logging
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# ==========================================
# Logging Configuration
# ==========================================
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


# ==========================================
# Model Architecture
# ==========================================
class SiameseNetworkMobile(nn.Module):
    """
    Siamese Network architecture based on MobileNetV2.
    Includes a custom projection head and L2-normalization for metric learning.
    Must match the training architecture exactly for correct weight loading.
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x)
        # Apply L2 normalization to ensure embeddings reside on a unit hypersphere
        return F.normalize(out, p=2, dim=1)


# ==========================================
# ONNX Export Pipeline
# ==========================================
def export_to_onnx() -> None:
    """
    Exports the trained PyTorch model to ONNX format for optimized edge inference.
    Includes constant folding and dynamic batch axis configuration.
    """
    weights_path = Path("siamese_mobilenet_v2_best.pth")
    onnx_output_path = Path("drone_model_v2_best.onnx")

    logger.info("Initializing model architecture...")
    model = SiameseNetworkMobile()

    if not weights_path.exists():
        logger.error(f"Weights file not found at {weights_path}. Aborting export.")
        return

    logger.info(f"Loading trained weights from {weights_path}...")
    model.load_state_dict(
        torch.load(weights_path, map_location=torch.device('cpu'), weights_only=True)
    )

    # Crucial: Switch to eval mode to freeze BatchNorm and disable Dropout
    model.eval()

    # Define a dummy input tensor matching the expected input dimensions (Batch, C, H, W)
    dummy_input = torch.randn(1, 3, 448, 448)

    logger.info("Starting ONNX export process...")
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_output_path),
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )

    logger.info(f"Successfully exported optimized model to {onnx_output_path}")


if __name__ == "__main__":
    export_to_onnx()