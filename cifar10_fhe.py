"""
CIFAR-10 with Fully Homomorphic Encryption (FHE) using PyTorch and TenSEAL
===========================================================================
This project demonstrates privacy-preserving inference on CIFAR-10 images
using Fully Homomorphic Encryption (FHE). A lightweight CNN is trained on
plaintext data, then inference is performed on both plaintext and
homomorphically encrypted data. We compare accuracy, latency, and
visualize what the model learns (filters, activations, encrypted vs.
plaintext decision boundaries).

Key concepts demonstrated:
- CKKS scheme (approximate arithmetic over reals, suitable for neural nets)
- Encrypted inference: model weights in plaintext, inputs encrypted
- Filter visualization (what convolutions learn)
- Activation map comparison (encrypted vs. plaintext)
- Latency / accuracy trade-off analysis
"""

# ── Standard library ─────────────────────────────────────────────────────────
import logging
import os
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import tenseal as ts
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch

warnings.filterwarnings("ignore")
matplotlib.use("Agg")  # Headless rendering (no display required)

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
CIFAR10_CLASSES: list[str] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
SEED: int = 42
DATA_DIR: str = "/mnt/d/Datasets/"
OUTPUT_DIR: str = "./fhe_outputs"
BATCH_SIZE: int = 64
EPOCHS: int = 10  # Increase for better accuracy; kept low for demo speed
LR: float = 0.001
WEIGHT_DECAY: float = 1e-4
N_FHE_SAMPLES: int = 8  # FHE inference is slow; we test on a small subset
POLY_MODULUS_DEGREE: int = 8192  # CKKS ring dimension (power of 2)
COEFF_MOD_BIT_SIZES: list[int] = [60, 40, 40, 60]  # Bit sizes of coefficient moduli
SCALE: int = 2**40  # Encoding scale for CKKS (precision/noise trade-off)

# ── Reproducibility ────────────────────────────────────────────────────────────
torch.manual_seed(SEED)
np.random.seed(SEED)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        1. DATA LOADING                                      ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


class _SyntheticCIFAR10(torch.utils.data.Dataset):
    """
    In-memory CIFAR-10-compatible dataset loaded from the binary pickle files
    produced by torchvision (or our synthetic generator).

    This bypasses torchvision's MD5 integrity check so the project runs both
    on the official CIFAR-10 download and on synthetic demo data.

    Args:
        data_dir:  Path to the ``cifar-10-batches-py`` folder.
        train:     If True, loads the 5 training batches; otherwise the test batch.
        transform: Optional transform applied to each PIL image.
    """

    TRAIN_BATCHES: list[str] = [
        "data_batch_1",
        "data_batch_2",
        "data_batch_3",
        "data_batch_4",
        "data_batch_5",
    ]
    TEST_BATCH: str = "test_batch"

    def __init__(
        self,
        data_dir: str,
        train: bool = True,
        transform=None,
    ) -> None:
        self.transform = transform
        self.data: np.ndarray = np.empty((0, 3072), dtype=np.uint8)
        self.labels: list[int] = []

        batch_files = self.TRAIN_BATCHES if train else [self.TEST_BATCH]
        folder = Path(data_dir) / "cifar-10-batches-py"

        for fname in batch_files:
            fpath = folder / fname
            if not fpath.exists():
                raise FileNotFoundError(
                    f"CIFAR-10 batch not found: {fpath}\n"
                    "Run with download=True or provide synthetic data."
                )
            with open(fpath, "rb") as f:
                entry = pickle.load(f, encoding="bytes")
            # torchvision pickles use b'' byte keys
            key_data = b"data" if b"data" in entry else "data"
            key_labels = b"labels" if b"labels" in entry else "labels"
            self.data = np.vstack([self.data, entry[key_data]])
            self.labels.extend([int(l) for l in entry[key_labels]])

        # Reshape to (N, 3, 32, 32) — CIFAR stores channel-first
        self.data = self.data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # (N,H,W,C)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img_np = self.data[idx]  # (32, 32, 3) uint8
        from PIL import Image

        img = Image.fromarray(img_np)
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def load_cifar10(
    batch_size: int = BATCH_SIZE,
    data_dir: str = DATA_DIR,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Load CIFAR-10 train/test DataLoaders from local binary pickle files.

    Supports both the official torchvision download and synthetic demo data.
    Training augmentation:
      - Random horizontal flip
      - Random 4-pixel padding + crop → implicit translation invariance

    Normalization: channel-wise mean/std of CIFAR-10 training set.

    Args:
        batch_size: Mini-batch size for both loaders.
        data_dir:   Root directory containing the ``cifar-10-batches-py`` folder.

    Returns:
        (train_loader, test_loader) tuple of DataLoader objects.
    """
    import pickle  # noqa: F811 — ensure available inside function scope

    # Per-channel mean and std computed on the CIFAR-10 training split
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)

    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    log.info("Loading CIFAR-10 dataset …")
    train_dataset = _SyntheticCIFAR10(data_dir, train=True, transform=train_transform)
    test_dataset = _SyntheticCIFAR10(data_dir, train=False, transform=test_transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    log.info(
        f"  Train samples: {len(train_dataset):,}  |  "
        f"Test samples: {len(test_dataset):,}"
    )
    return train_loader, test_loader


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        2. MODEL DEFINITION                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


def build_model(num_classes: int = 10) -> nn.Module:
    """
    Build a compact CNN suitable for both plaintext and FHE inference.

    Architecture rationale for FHE compatibility:
      - No MaxPool (non-polynomial operation) → replaced with strided Conv
      - ReLU activations work fine in plaintext training; for FHE inference
        we approximate them with square activations (x²) — the approximation
        is applied only during the encrypted forward pass.
      - Small spatial resolution after conv stack → short FC layers → faster
        FHE encryption & evaluation.

    Architecture:
        Conv(3→32, 3×3, stride=2) → BN → ReLU
        Conv(32→64, 3×3, stride=2) → BN → ReLU
        Conv(64→128, 3×3, stride=2) → BN → ReLU
        AdaptiveAvgPool(2×2)
        Flatten → FC(512→256) → ReLU → Dropout(0.3)
                → FC(256→128) → ReLU
                → FC(128→num_classes)

    Args:
        num_classes: Number of output logit dimensions.

    Returns:
        Initialised nn.Sequential model on CPU.
    """
    model = nn.Sequential(
        # ── Block 1 ──────────────────────────────────────────────────────────
        nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        # ── Block 2 ──────────────────────────────────────────────────────────
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        # ── Block 3 ──────────────────────────────────────────────────────────
        nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        # ── Pooling + Flatten ─────────────────────────────────────────────────
        nn.AdaptiveAvgPool2d((2, 2)),  # → (128, 2, 2)
        nn.Flatten(),  # → 512
        # ── Classifier ────────────────────────────────────────────────────────
        nn.Linear(512, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, 128),
        nn.ReLU(inplace=True),
        nn.Linear(128, num_classes),
    )

    # Xavier initialisation for stable training
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.xavier_uniform_(m.weight)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    return model


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        3. TRAINING                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


def train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: Optional[torch.cuda.amp.GradScaler],
) -> tuple[float, float]:
    """
    Run one training epoch with optional AMP (mixed-precision).

    Args:
        model:      Neural network (training mode).
        loader:     Training DataLoader.
        optimizer:  Gradient-based optimiser.
        criterion:  Loss function (CrossEntropyLoss).
        device:     torch device (cpu / cuda).
        scaler:     AMP GradScaler; None on CPU.

    Returns:
        (avg_loss, accuracy) for this epoch.
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        if scaler is not None:
            # Mixed-precision forward pass (faster on CUDA)
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
    Evaluate model on a DataLoader (no gradient computation).

    Returns:
        (avg_loss, accuracy) on the provided dataset.
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def train_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    epochs: int = EPOCHS,
    lr: float = LR,
) -> dict[str, list[float]]:
    """
    Full training loop with cosine-annealing LR schedule.

    Saves the best model (by test accuracy) to OUTPUT_DIR/best_model.pth.

    Args:
        model:        Uninitialised or pre-trained model.
        train_loader: Training DataLoader.
        test_loader:  Validation DataLoader.
        epochs:       Number of full passes over the training set.
        lr:           Initial learning rate for Adam.

    Returns:
        history dict with keys: train_loss, train_acc, test_loss, test_acc.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Training on: {device}")
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # AMP only on CUDA
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
    }
    best_acc = 0.0
    save_path = Path(OUTPUT_DIR) / "best_model.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        tr_loss, tr_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["test_loss"].append(te_loss)
        history["test_acc"].append(te_acc)

        elapsed = time.time() - t0
        log.info(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {tr_loss:.4f}  Acc: {tr_acc * 100:.2f}% | "
            f"Test Loss: {te_loss:.4f}  Acc: {te_acc * 100:.2f}% | "
            f"LR: {scheduler.get_last_lr()[0]:.6f} | {elapsed:.1f}s"
        )

        if te_acc > best_acc:
            best_acc = te_acc
            torch.save(model.state_dict(), save_path)
            log.info(f"  ✓ New best model saved  (acc={best_acc * 100:.2f}%)")

    log.info(f"Training complete. Best test accuracy: {best_acc * 100:.2f}%")

    # Reload best weights for downstream use
    model.load_state_dict(torch.load(save_path, map_location=device))
    return history


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        4. FHE CONTEXT & UTILITIES                           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


def create_ckks_context() -> ts.Context:
    """
    Create a TenSEAL CKKS context for homomorphic encryption.

    CKKS (Cheon-Kim-Kim-Song) scheme:
      - Operates on *approximate* real/complex numbers.
      - Supports addition and multiplication on encrypted vectors.
      - poly_modulus_degree: ring dimension N; larger → more security / slower.
      - coeff_mod_bit_sizes: defines the "level" chain; each multiplication
        consumes one level. The first and last entries are special moduli.
      - scale: encoding precision (higher → more precise, but less levels).

    Returns:
        Configured ts.Context with galois keys and relin keys generated.
    """
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=POLY_MODULUS_DEGREE,
        coeff_mod_bit_sizes=COEFF_MOD_BIT_SIZES,
    )
    ctx.generate_galois_keys()  # Required for rotations (used in conv)
    ctx.global_scale = SCALE
    return ctx


def encrypt_vector(
    ctx: ts.Context,
    data: np.ndarray,
) -> ts.CKKSVector:
    """
    Encrypt a 1-D float numpy array into a CKKS ciphertext vector.

    The CKKS scheme packs multiple plaintext slots into one ciphertext,
    so the entire flattened feature vector is a single encrypted object.

    Args:
        ctx:  TenSEAL CKKS context (holds public key, params).
        data: 1-D numpy array of real values.

    Returns:
        Encrypted CKKSVector.

    Raises:
        ValueError: If data is not 1-D.
        RuntimeError: If TenSEAL encryption fails.
    """
    if data.ndim != 1:
        raise ValueError(
            f"Expected 1-D array for encryption, got shape {data.shape}. "
            "Flatten before calling encrypt_vector()."
        )
    try:
        return ts.ckks_vector(ctx, data.tolist())
    except Exception as exc:
        raise RuntimeError(f"TenSEAL encryption error: {exc}") from exc


def decrypt_vector(enc_vec: ts.CKKSVector) -> np.ndarray:
    """
    Decrypt a CKKSVector back to a numpy array of floats.

    Note: CKKS is *approximate*; small numerical errors are expected.

    Args:
        enc_vec: Encrypted CKKSVector produced by ts.ckks_vector().

    Returns:
        Numpy array of decrypted (approximate) floats.
    """
    try:
        return np.array(enc_vec.decrypt())
    except Exception as exc:
        raise RuntimeError(f"TenSEAL decryption error: {exc}") from exc


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        5. FHE INFERENCE                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


def extract_fc_weights(model: nn.Module) -> list[dict[str, np.ndarray]]:
    """
    Extract the two final fully-connected layer weights + biases from the model.

    For FHE inference we split the pipeline:
      1. Convolutional feature extraction runs in *plaintext* (computationally
         expensive convolutions; FHE over full conv layers is impractical today).
      2. The FC layers are evaluated *homomorphically* on the encrypted feature
         vector — this is the privacy-sensitive part of inference.

    Args:
        model: Trained nn.Module (Sequential).

    Returns:
        List of dicts with 'weight' (2-D np.ndarray) and 'bias' (1-D np.ndarray)
        for each Linear layer (in order from first to last).
    """
    layers: list[dict[str, np.ndarray]] = []
    for module in model.modules():
        if isinstance(module, nn.Linear):
            layers.append(
                {
                    "weight": module.weight.detach().cpu().numpy(),
                    "bias": module.bias.detach().cpu().numpy(),
                }
            )
    return layers


def plaintext_fc_forward(
    features: np.ndarray,
    fc_layers: list[dict[str, np.ndarray]],
) -> np.ndarray:
    """
    Run fully-connected layers in plaintext (for reference / speed comparison).

    Activation: square function x² (polynomial; FHE-compatible approximation
    of ReLU). Using the same activation for both plaintext and FHE paths
    ensures a fair accuracy comparison.

    Args:
        features:  1-D feature vector output from the conv backbone.
        fc_layers: List of {'weight', 'bias'} dicts (from extract_fc_weights).

    Returns:
        Logit vector (1-D numpy array of length num_classes).
    """
    x = features.copy()
    for i, layer in enumerate(fc_layers):
        # Linear transform: y = xW^T + b
        x = x @ layer["weight"].T + layer["bias"]
        # Square activation after every layer except the last (output layer)
        if i < len(fc_layers) - 1:
            x = x**2
    return x


def encrypted_fc_forward(
    enc_features: ts.CKKSVector,
    fc_layers: list[dict[str, np.ndarray]],
) -> np.ndarray:
    """
    Run fully-connected layers homomorphically on an encrypted feature vector.

    Operations on CKKSVector:
      - .mm(W)   → matrix-vector multiply (W is plaintext weight matrix)
      - .add(b)  → add plaintext bias vector
      - .square()→ element-wise x² (polynomial; one HE multiplication level)

    The plaintext operations (mm, add) do NOT reveal the encrypted inputs.
    .square() consumes one ciphertext level (modulus switching happens inside).

    Args:
        enc_features: Encrypted 1-D feature vector (CKKSVector).
        fc_layers:    Plaintext FC layer weights from extract_fc_weights().

    Returns:
        Decrypted logit vector as numpy array.

    Raises:
        RuntimeError: If a homomorphic operation fails (e.g., level budget
                      exhausted — increase COEFF_MOD_BIT_SIZES if this occurs).
    """
    try:
        enc_x = enc_features
        for i, layer in enumerate(fc_layers):
            W = layer["weight"].tolist()  # TenSEAL expects list-of-lists
            b = layer["bias"].tolist()
            enc_x = enc_x.mm(W)  # Encrypted matmul
            enc_x = enc_x + b  # Add plaintext bias
            if i < len(fc_layers) - 1:
                enc_x = enc_x.square()  # Polynomial activation (uses 1 level)
        return decrypt_vector(enc_x)
    except Exception as exc:
        raise RuntimeError(f"Encrypted FC forward failed: {exc}") from exc


def get_conv_features(
    model: nn.Module,
    image_tensor: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """
    Run the convolutional backbone in plaintext to extract a feature vector.

    We stop just before the first Linear layer; the resulting 512-dim vector
    is the plaintext "embedding" that gets encrypted for FHE-based FC inference.

    Args:
        model:        Full trained model (nn.Sequential).
        image_tensor: Single image tensor of shape (1, C, H, W).
        device:       Torch device.

    Returns:
        Flattened feature vector as 1-D numpy array (length 512).
    """
    # Collect all layers up to (but not including) the first Linear layer
    conv_layers: list[nn.Module] = []
    for module in model.children():
        if isinstance(module, nn.Linear):
            break
        conv_layers.append(module)

    backbone = nn.Sequential(*conv_layers).to(device).eval()

    with torch.no_grad():
        features = backbone(image_tensor.to(device))

    return features.cpu().numpy().flatten()


def run_fhe_inference(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    n_samples: int = N_FHE_SAMPLES,
) -> dict:
    """
    Run and compare plaintext vs. FHE inference on n_samples test images.

    Pipeline for each sample:
      ┌──────────────────────────────────────────────────────────┐
      │  image (plaintext)                                        │
      │     ↓                                                    │
      │  Conv backbone  (plaintext — runs in PyTorch)            │
      │     ↓                                                    │
      │  feature vec (512-dim plaintext)                         │
      │     ├─────────────────────────────────────────────┐      │
      │     ↓ encrypt (CKKS)                              ↓      │
      │  encrypted features              plaintext features      │
      │     ↓ homomorphic FC             ↓ numpy FC              │
      │  encrypted logits               plaintext logits         │
      │     ↓ decrypt                                            │
      │  ~logits (approx)               exact logits             │
      │     ↓ argmax                    ↓ argmax                 │
      │  FHE prediction                 Plaintext prediction     │
      └──────────────────────────────────────────────────────────┘

    Args:
        model:      Trained model (best weights already loaded).
        test_loader:CIFAR-10 test DataLoader.
        n_samples:  How many test images to evaluate (FHE is ~10-30s/sample).

    Returns:
        Dict with keys:
          plain_preds   : list of plaintext predictions
          fhe_preds     : list of FHE predictions
          true_labels   : list of ground-truth labels
          plain_times   : per-sample plaintext inference time (s)
          fhe_times     : per-sample FHE inference time (s)
          plain_logits  : list of plaintext logit vectors
          fhe_logits    : list of decrypted FHE logit vectors
          images        : list of raw image tensors (for visualisation)
          errors        : list of (index, error_msg) for any failed FHE samples
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    ctx = create_ckks_context()
    fc_layers = extract_fc_weights(model)

    results: dict = {
        "plain_preds": [],
        "fhe_preds": [],
        "true_labels": [],
        "plain_times": [],
        "fhe_times": [],
        "plain_logits": [],
        "fhe_logits": [],
        "images": [],
        "errors": [],
    }

    log.info(f"Starting FHE inference on {n_samples} samples …")
    log.info(
        f"  CKKS params: poly_modulus_degree={POLY_MODULUS_DEGREE}, "
        f"scale=2^{int(np.log2(SCALE))}"
    )

    sample_idx = 0
    for images, labels in test_loader:
        for i in range(images.size(0)):
            if sample_idx >= n_samples:
                break

            img = images[i : i + 1]  # shape: (1, 3, 32, 32)
            label = labels[i].item()

            # ── Step 1: Conv backbone (plaintext) ────────────────────────────
            features = get_conv_features(model, img, device)  # (512,)

            # ── Step 2a: Plaintext FC inference ──────────────────────────────
            t0_plain = time.time()
            plain_logits = plaintext_fc_forward(features, fc_layers)
            plain_time = time.time() - t0_plain
            plain_pred = int(np.argmax(plain_logits))

            # ── Step 2b: FHE inference ────────────────────────────────────────
            fhe_logits = None
            fhe_pred = -1
            fhe_time = float("nan")
            try:
                enc_features = encrypt_vector(ctx, features)

                t0_fhe = time.time()
                fhe_logits = encrypted_fc_forward(enc_features, fc_layers)
                fhe_time = time.time() - t0_fhe
                fhe_pred = int(np.argmax(fhe_logits[:10]))  # first 10 slots

            except Exception as exc:
                err_msg = str(exc)
                log.warning(f"  Sample {sample_idx}: FHE failed — {err_msg}")
                results["errors"].append((sample_idx, err_msg))

            # ── Collect results ───────────────────────────────────────────────
            results["plain_preds"].append(plain_pred)
            results["fhe_preds"].append(fhe_pred)
            results["true_labels"].append(label)
            results["plain_times"].append(plain_time)
            results["fhe_times"].append(fhe_time)
            results["plain_logits"].append(plain_logits)
            results["fhe_logits"].append(
                fhe_logits[:10] if fhe_logits is not None else None
            )
            results["images"].append(img.squeeze(0))

            log.info(
                f"  [{sample_idx + 1:02d}/{n_samples}] "
                f"True: {CIFAR10_CLASSES[label]:10s} | "
                f"Plain: {CIFAR10_CLASSES[plain_pred]:10s} | "
                f"FHE: {CIFAR10_CLASSES[fhe_pred] if fhe_pred >= 0 else 'ERROR':10s} | "
                f"Plain: {plain_time * 1000:.1f}ms  FHE: {fhe_time:.2f}s"
            )

            sample_idx += 1

        if sample_idx >= n_samples:
            break

    # ── Summary statistics ────────────────────────────────────────────────────
    valid = [i for i, p in enumerate(results["fhe_preds"]) if p >= 0]
    if valid:
        plain_acc = np.mean(
            [results["plain_preds"][i] == results["true_labels"][i] for i in valid]
        )
        fhe_acc = np.mean(
            [results["fhe_preds"][i] == results["true_labels"][i] for i in valid]
        )
        agreement = np.mean(
            [results["plain_preds"][i] == results["fhe_preds"][i] for i in valid]
        )
        log.info("── FHE Inference Summary ─────────────────────────────────")
        log.info(f"  Samples tested         : {n_samples}")
        log.info(f"  Successful FHE runs    : {len(valid)}")
        log.info(f"  Plaintext accuracy     : {plain_acc * 100:.1f}%")
        log.info(f"  FHE accuracy           : {fhe_acc * 100:.1f}%")
        log.info(f"  Plain↔FHE agreement    : {agreement * 100:.1f}%")
        log.info(
            f"  Avg plain latency      : {np.mean(results['plain_times']) * 1000:.2f} ms"
        )
        log.info(f"  Avg FHE latency        : {np.nanmean(results['fhe_times']):.2f} s")

    return results


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        6. VISUALISATIONS                                    ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


def _save(fig: plt.Figure, name: str) -> None:
    """Save a matplotlib figure to OUTPUT_DIR as a high-resolution PNG."""
    path = Path(OUTPUT_DIR) / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    log.info(f"  Saved: {path}")
    plt.close(fig)


def plot_training_history(history: dict[str, list[float]]) -> None:
    """
    Plot training / validation loss and accuracy curves side by side.

    Shows:
      - Left:  Cross-entropy loss over epochs for both splits.
      - Right: Classification accuracy (%) over epochs for both splits.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0f1117")
    for ax in axes:
        ax.set_facecolor("#1a1d2e")
        ax.tick_params(colors="#c0c8e8")
        for spine in ax.spines.values():
            spine.set_color("#2e3354")

    # ── Loss ──────────────────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], color="#4fc3f7", lw=2, label="Train")
    ax.plot(epochs, history["test_loss"], color="#f48fb1", lw=2, label="Test", ls="--")
    ax.set_title("Loss", color="#e8eaf6", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch", color="#c0c8e8")
    ax.set_ylabel("Cross-Entropy Loss", color="#c0c8e8")
    ax.legend(facecolor="#0f1117", labelcolor="#c0c8e8")
    ax.grid(alpha=0.2, color="#3a3f6e")

    # ── Accuracy ──────────────────────────────────────────────────────────────
    ax = axes[1]
    ax.plot(
        epochs,
        [a * 100 for a in history["train_acc"]],
        color="#4fc3f7",
        lw=2,
        label="Train",
    )
    ax.plot(
        epochs,
        [a * 100 for a in history["test_acc"]],
        color="#f48fb1",
        lw=2,
        label="Test",
        ls="--",
    )
    best_e = int(np.argmax(history["test_acc"])) + 1
    best_a = max(history["test_acc"]) * 100
    ax.axvline(best_e, color="#ffb74d", lw=1.2, ls=":", alpha=0.8)
    ax.annotate(
        f"Best {best_a:.1f}%",
        xy=(best_e, best_a),
        xytext=(best_e + 0.5, best_a - 3),
        color="#ffb74d",
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color="#ffb74d"),
    )
    ax.set_title("Accuracy", color="#e8eaf6", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch", color="#c0c8e8")
    ax.set_ylabel("Accuracy (%)", color="#c0c8e8")
    ax.legend(facecolor="#0f1117", labelcolor="#c0c8e8")
    ax.grid(alpha=0.2, color="#3a3f6e")

    fig.suptitle(
        "CIFAR-10 Training History",
        color="#e8eaf6",
        fontsize=16,
        fontweight="bold",
        y=1.02,
    )
    _save(fig, "01_training_history.png")


def plot_conv_filters(model: nn.Module) -> None:
    """
    Visualise the 32 learned 3×3 convolution filters from the first conv layer.

    Each filter has 3 input channels (RGB). We display the mean across channels
    for a grayscale overview, and then show the per-channel RGB tile separately.
    This reveals what low-level features (edges, colours, textures) the model
    has learned to detect.
    """
    # Extract first conv weight: shape (32, 3, 3, 3)
    first_conv = next(m for m in model.modules() if isinstance(m, nn.Conv2d))
    weights = first_conv.weight.detach().cpu().numpy()  # (32, 3, 3, 3)

    # Normalise each filter independently to [0, 1] for display
    n_filters = weights.shape[0]
    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    fig.patch.set_facecolor("#0f1117")
    fig.suptitle(
        "Conv Layer 1 — 32 Learned Filters (RGB → mean)",
        color="#e8eaf6",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx >= n_filters:
            continue
        f = weights[idx]  # (3, H, W)
        f_rgb = np.transpose(f, (1, 2, 0))  # (H, W, 3)
        # Min-max normalise to [0, 1] for display
        lo, hi = f_rgb.min(), f_rgb.max()
        f_rgb = (f_rgb - lo) / (hi - lo + 1e-8)
        ax.imshow(f_rgb, interpolation="nearest")
        ax.set_title(f"F{idx}", color="#8898c8", fontsize=7, pad=1)

    plt.tight_layout()
    _save(fig, "02_conv_filters.png")


def plot_activation_maps(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    n_images: int = 4,
) -> None:
    """
    Visualise intermediate activation maps for a few test images.

    For each image we show:
      Row 0: Original image
      Row 1: Mean activation after Conv Block 1
      Row 2: Mean activation after Conv Block 2
      Row 3: Mean activation after Conv Block 3

    Mean across channels is taken to produce a single-channel heat map.
    This shows how spatial information is progressively abstracted.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    # Gather a few test images (one per class if possible)
    images_list: list[torch.Tensor] = []
    labels_list: list[int] = []
    seen_classes: set[int] = set()

    for imgs, lbls in test_loader:
        for j in range(imgs.size(0)):
            cls = lbls[j].item()
            if cls not in seen_classes:
                images_list.append(imgs[j])
                labels_list.append(cls)
                seen_classes.add(cls)
            if len(images_list) >= n_images:
                break
        if len(images_list) >= n_images:
            break

    # Register forward hooks on each BatchNorm after a Conv
    activations: dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(name: str):
        def hook(module, inp, out):
            activations[name] = out.detach().cpu()

        return hook

    layer_names = []
    for i, module in enumerate(model.children()):
        if isinstance(module, nn.BatchNorm2d):
            tag = f"conv_block_{len(layer_names) + 1}"
            layer_names.append(tag)
            hooks.append(module.register_forward_hook(make_hook(tag)))
        if len(layer_names) == 3:
            break

    fig, axes = plt.subplots(n_images, 4, figsize=(14, 3.5 * n_images))
    fig.patch.set_facecolor("#0f1117")

    cmap_heat = LinearSegmentedColormap.from_list(
        "heat", ["#0f1117", "#1a3a6e", "#2196f3", "#4fc3f7", "#e0f7fa"]
    )

    cifar_mean = np.array([0.4914, 0.4822, 0.4465])
    cifar_std = np.array([0.2023, 0.1994, 0.2010])

    for row, (img, lbl) in enumerate(zip(images_list, labels_list)):
        activations.clear()
        inp = img.unsqueeze(0).to(device)
        with torch.no_grad():
            model(inp)

        # Column 0: original image (un-normalise for display)
        img_np = img.numpy().transpose(1, 2, 0)
        img_np = img_np * cifar_std + cifar_mean
        img_np = np.clip(img_np, 0, 1)

        ax = axes[row, 0]
        ax.imshow(img_np)
        ax.set_title(
            CIFAR10_CLASSES[lbl], color="#e8eaf6", fontsize=10, fontweight="bold"
        )
        ax.axis("off")

        # Columns 1-3: activation maps for each conv block
        for col, tag in enumerate(layer_names, start=1):
            ax = axes[row, col]
            act = activations.get(tag)
            if act is None:
                ax.axis("off")
                continue
            mean_act = act[0].mean(dim=0).numpy()  # average channels
            ax.imshow(mean_act, cmap=cmap_heat, interpolation="bilinear")
            ax.set_title(f"{tag} ({act.shape[1]}ch)", color="#8898c8", fontsize=9)
            ax.axis("off")

    col_titles = ["Input Image", "After Conv1", "After Conv2", "After Conv3"]
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(
            f"{col_titles[c]}\n{axes[0, c].get_title()}",
            color="#e8eaf6" if c == 0 else "#8898c8",
            fontsize=9,
        )

    fig.suptitle(
        "Activation Maps — What Each Conv Block Responds To",
        color="#e8eaf6",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()

    for h in hooks:
        h.remove()

    _save(fig, "03_activation_maps.png")


def plot_fhe_comparison(results: dict) -> None:
    """
    Plot a visual summary comparing plaintext and FHE inference results.

    Panel layout:
      A) Sample images with true / plain / FHE prediction labels
      B) Logit vector comparison (plaintext vs. decrypted FHE) for 3 samples
      C) Latency comparison bar chart (log scale)
      D) Agreement / accuracy summary table
    """
    valid_idx = [i for i, p in enumerate(results["fhe_preds"]) if p >= 0]
    if not valid_idx:
        log.warning("No valid FHE results to plot.")
        return

    cifar_mean = np.array([0.4914, 0.4822, 0.4465])
    cifar_std = np.array([0.2023, 0.1994, 0.2010])

    n_show = min(8, len(valid_idx))
    show = valid_idx[:n_show]

    fig = plt.figure(figsize=(20, 18), facecolor="#0f1117")
    gs = gridspec.GridSpec(
        3,
        4,
        figure=fig,
        hspace=0.55,
        wspace=0.45,
        top=0.94,
        bottom=0.06,
        left=0.06,
        right=0.97,
    )

    # ── A) Sample predictions ─────────────────────────────────────────────────
    for k, idx in enumerate(show):
        ax = fig.add_subplot(gs[0, k % 4]) if k < 4 else fig.add_subplot(gs[1, k % 4])
        img_np = results["images"][idx].numpy().transpose(1, 2, 0)
        img_np = img_np * cifar_std + cifar_mean
        img_np = np.clip(img_np, 0, 1)
        ax.imshow(img_np, interpolation="nearest")
        ax.axis("off")

        true_cls = CIFAR10_CLASSES[results["true_labels"][idx]]
        plain_cls = CIFAR10_CLASSES[results["plain_preds"][idx]]
        fhe_cls = CIFAR10_CLASSES[results["fhe_preds"][idx]]

        plain_color = "#a5d6a7" if plain_cls == true_cls else "#ef9a9a"
        fhe_color = "#4fc3f7" if fhe_cls == true_cls else "#ff8a65"

        ax.set_title(
            f"True: {true_cls}\nPlain: {plain_cls}\nFHE: {fhe_cls}",
            color="#e8eaf6",
            fontsize=7.5,
            pad=2,
        )
        # Green border if both correct, red if either wrong
        border_color = (
            "#69f0ae" if (plain_cls == true_cls and fhe_cls == true_cls) else "#ff5252"
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2)

    # ── B) Logit comparison for 3 samples ─────────────────────────────────────
    logit_samples = valid_idx[:3]
    x = np.arange(10)
    width = 0.35
    for k, idx in enumerate(logit_samples):
        ax = fig.add_subplot(gs[2, k])
        ax.set_facecolor("#1a1d2e")
        p_logits = results["plain_logits"][idx]
        f_logits = results["fhe_logits"][idx]
        if f_logits is None:
            continue
        # Softmax for readability
        p_soft = np.exp(p_logits) / np.exp(p_logits).sum()
        f_soft = np.exp(f_logits) / np.exp(f_logits).sum()
        bars_p = ax.bar(
            x - width / 2, p_soft, width, color="#4fc3f7", label="Plaintext", alpha=0.85
        )
        bars_f = ax.bar(
            x + width / 2, f_soft, width, color="#f48fb1", label="FHE", alpha=0.85
        )
        true_lbl = results["true_labels"][idx]
        ax.set_xticks(x)
        ax.set_xticklabels(
            [c[:4] for c in CIFAR10_CLASSES], rotation=45, fontsize=7, color="#c0c8e8"
        )
        ax.tick_params(colors="#c0c8e8")
        ax.set_title(
            f"Logits sample #{idx} — {CIFAR10_CLASSES[true_lbl]}",
            color="#e8eaf6",
            fontsize=9,
        )
        ax.legend(fontsize=7, facecolor="#0f1117", labelcolor="#c0c8e8")
        ax.set_ylabel("Softmax prob.", color="#c0c8e8", fontsize=8)
        for spine in ax.spines.values():
            spine.set_color("#2e3354")
        ax.set_facecolor("#1a1d2e")
        ax.grid(axis="y", alpha=0.15, color="#3a3f6e")

    # ── C) Latency comparison ─────────────────────────────────────────────────
    ax = fig.add_subplot(gs[2, 3])
    ax.set_facecolor("#1a1d2e")

    plain_ms = np.array(results["plain_times"]) * 1000
    fhe_s = np.array([t for t in results["fhe_times"] if not np.isnan(t)])

    categories = ["Plaintext FC\n(ms)", "FHE FC\n(s)"]
    means = [plain_ms.mean(), fhe_s.mean() if len(fhe_s) else 0]
    stds = [plain_ms.std(), fhe_s.std() if len(fhe_s) > 1 else 0]
    colors = ["#4fc3f7", "#f48fb1"]

    bars = ax.bar(
        categories,
        means,
        color=colors,
        alpha=0.85,
        yerr=stds,
        capsize=6,
        ecolor="#ffb74d",
    )
    ax.set_title("Inference Latency\n(FC layers only)", color="#e8eaf6", fontsize=9)
    ax.tick_params(colors="#c0c8e8")
    for spine in ax.spines.values():
        spine.set_color("#2e3354")
    ax.grid(axis="y", alpha=0.15, color="#3a3f6e")
    ax.set_ylabel("Time", color="#c0c8e8", fontsize=8)

    # Annotate exact values
    for bar, val, unit in zip(bars, means, ["ms", "s"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + bar.get_height() * 0.05,
            f"{val:.2f} {unit}",
            ha="center",
            color="#e8eaf6",
            fontsize=8,
        )

    fig.suptitle(
        "FHE vs Plaintext Inference — CIFAR-10",
        color="#e8eaf6",
        fontsize=16,
        fontweight="bold",
    )
    _save(fig, "04_fhe_comparison.png")


def plot_class_accuracy(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
) -> None:
    """
    Compute and plot per-class accuracy on the full test set (plaintext).

    The radar-style bar chart shows which CIFAR-10 classes are hardest for
    the model. Visually similar classes (cat/dog, automobile/truck) typically
    have lower accuracy.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    class_correct = np.zeros(10, dtype=int)
    class_total = np.zeros(10, dtype=int)

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            for cls in range(10):
                mask = labels == cls
                class_correct[cls] += (preds[mask] == cls).sum().item()
                class_total[cls] += mask.sum().item()

    accs = class_correct / np.maximum(class_total, 1) * 100

    fig, ax = plt.subplots(figsize=(12, 6), facecolor="#0f1117")
    ax.set_facecolor("#1a1d2e")

    palette = plt.cm.get_cmap("cool", 10)
    colors = [palette(i / 10) for i in range(10)]
    bars = ax.bar(CIFAR10_CLASSES, accs, color=colors, width=0.65, edgecolor="#0f1117")

    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            color="#e8eaf6",
        )

    ax.axhline(
        accs.mean(), color="#ffb74d", lw=1.5, ls="--", label=f"Mean {accs.mean():.1f}%"
    )
    ax.set_ylim(0, 100)
    ax.set_title(
        "Per-Class Accuracy on CIFAR-10 Test Set",
        color="#e8eaf6",
        fontsize=14,
        fontweight="bold",
    )
    ax.tick_params(colors="#c0c8e8")
    ax.set_ylabel("Accuracy (%)", color="#c0c8e8")
    for spine in ax.spines.values():
        spine.set_color("#2e3354")
    ax.grid(axis="y", alpha=0.2, color="#3a3f6e")
    ax.legend(facecolor="#0f1117", labelcolor="#c0c8e8")
    _save(fig, "05_class_accuracy.png")


def plot_fhe_error_analysis(results: dict) -> None:
    """
    Quantify the approximation error introduced by CKKS homomorphic encryption.

    For each valid sample we compute:
      L2 distance  : ||logit_plain - logit_fhe||₂
      Max abs diff : max|logit_plain - logit_fhe|
      Cosine sim   : similarity of the two logit vectors

    This illustrates that CKKS is approximate but maintains sufficient
    precision for correct classification (argmax is preserved).
    """
    valid_idx = [
        i
        for i, (p, f) in enumerate(zip(results["plain_logits"], results["fhe_logits"]))
        if f is not None
    ]
    if not valid_idx:
        return

    l2_errors: list[float] = []
    max_errors: list[float] = []
    cos_sims: list[float] = []

    for i in valid_idx:
        p = np.array(results["plain_logits"][i])
        f = np.array(results["fhe_logits"][i])
        # Align length (plain might be 10; fhe is 10 slots too)
        min_len = min(len(p), len(f))
        p, f = p[:min_len], f[:min_len]

        l2_errors.append(np.linalg.norm(p - f))
        max_errors.append(np.max(np.abs(p - f)))
        denom = np.linalg.norm(p) * np.linalg.norm(f)
        cos_sims.append(np.dot(p, f) / (denom + 1e-12))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#0f1117")
    labels_x = [f"S{i}" for i in range(len(l2_errors))]

    datasets = [
        (axes[0], l2_errors, "L₂ Error", "#4fc3f7"),
        (axes[1], max_errors, "Max Abs Diff", "#f48fb1"),
        (axes[2], cos_sims, "Cosine Similarity", "#a5d6a7"),
    ]

    for ax, data, title, color in datasets:
        ax.set_facecolor("#1a1d2e")
        ax.bar(labels_x, data, color=color, alpha=0.85)
        ax.set_title(title, color="#e8eaf6", fontsize=12, fontweight="bold")
        ax.tick_params(colors="#c0c8e8", labelrotation=45)
        ax.set_xlabel("Sample", color="#c0c8e8")
        for spine in ax.spines.values():
            spine.set_color("#2e3354")
        ax.grid(axis="y", alpha=0.2, color="#3a3f6e")
        # Annotate mean
        mean_val = np.mean(data)
        ax.axhline(
            mean_val, color="#ffb74d", lw=1.5, ls="--", label=f"Mean: {mean_val:.4f}"
        )
        ax.legend(facecolor="#0f1117", labelcolor="#c0c8e8", fontsize=8)

    fig.suptitle(
        "CKKS Approximation Error: Plaintext vs. FHE Logits",
        color="#e8eaf6",
        fontsize=14,
        fontweight="bold",
    )
    _save(fig, "06_fhe_error_analysis.png")


def plot_fhe_pipeline_diagram() -> None:
    """
    Render an illustrated diagram of the FHE inference pipeline using
    matplotlib patches and text — no external diagram library needed.

    The diagram shows:
      Image → Conv backbone (plaintext) → Encrypt (CKKS) →
      Encrypted FC layers (HE) → Decrypt → Prediction
    """
    fig, ax = plt.subplots(figsize=(18, 7), facecolor="#0f1117")
    ax.set_facecolor("#0f1117")
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 7)
    ax.axis("off")

    # ── Helper: draw a styled box ──────────────────────────────────────────────
    def draw_box(
        cx: float, cy: float, w: float, h: float, text: str, color: str, sub: str = ""
    ) -> None:
        from matplotlib.patches import FancyBboxPatch

        box = FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.1",
            facecolor=color,
            edgecolor="#ffffff22",
            linewidth=1.5,
            zorder=3,
        )
        ax.add_patch(box)
        ax.text(
            cx,
            cy + (0.2 if sub else 0),
            text,
            ha="center",
            va="center",
            fontsize=10,
            color="#f0f4ff",
            fontweight="bold",
            zorder=4,
        )
        if sub:
            ax.text(
                cx,
                cy - 0.35,
                sub,
                ha="center",
                va="center",
                fontsize=7.5,
                color="#b0bcd0",
                zorder=4,
            )

    # ── Helper: draw an arrow ──────────────────────────────────────────────────
    def draw_arrow(x1: float, x2: float, y: float, label: str = "") -> None:
        ax.annotate(
            "",
            xy=(x2, y),
            xytext=(x1, y),
            arrowprops=dict(
                arrowstyle="-|>", color="#4fc3f7", lw=1.8, mutation_scale=18
            ),
            zorder=5,
        )
        if label:
            ax.text(
                (x1 + x2) / 2,
                y + 0.25,
                label,
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#90caf9",
                zorder=6,
            )

    y_main = 3.5

    # Boxes (cx, cy, w, h, text, colour, subtitle)
    boxes = [
        (1.5, y_main, 2.0, 1.6, "🖼  Input\nImage", "#1a237e", "32×32×3 (CIFAR-10)"),
        (4.2, y_main, 2.4, 1.6, "🧠 Conv\nBackbone", "#1b5e20", "Plaintext (PyTorch)"),
        (7.0, y_main, 2.4, 1.6, "🔐 CKKS\nEncrypt", "#4a148c", "TenSEAL CKKS"),
        (9.9, y_main, 2.4, 1.6, "🔒 Enc.\nFC Layers", "#b71c1c", "Homomorphic Eval"),
        (12.8, y_main, 2.4, 1.6, "🔓 CKKS\nDecrypt", "#e65100", "Approx. logits"),
        (15.7, y_main, 2.4, 1.6, "✅ Class\nPrediction", "#006064", "argmax(logits)"),
    ]
    for args in boxes:
        draw_box(*args)

    # Arrows
    arrow_pairs = [
        (2.5, 3.0, y_main, ""),
        (5.4, 5.8, y_main, "512-dim feature"),
        (8.2, 8.7, y_main, "CKKSVector"),
        (11.1, 11.6, y_main, "Encrypted"),
        (14.0, 14.5, y_main, "~logits"),
    ]
    for x1, x2, y, lbl in arrow_pairs:
        draw_arrow(x1, x2, y, lbl)

    # ── Privacy annotation ────────────────────────────────────────────────────
    from matplotlib.patches import FancyBboxPatch

    priv_box = FancyBboxPatch(
        (6.3, 1.2),
        7.0,
        0.85,
        boxstyle="round,pad=0.1",
        facecolor="#1a1a2e",
        edgecolor="#4fc3f7",
        linewidth=1.5,
        zorder=2,
        linestyle="--",
    )
    ax.add_patch(priv_box)
    ax.text(
        9.8,
        1.63,
        "🔐  Privacy-Preserving Zone  —  Model server NEVER sees plaintext data",
        ha="center",
        va="center",
        fontsize=9,
        color="#4fc3f7",
        zorder=3,
    )

    ax.set_title(
        "FHE Inference Pipeline — CIFAR-10 with TenSEAL CKKS",
        color="#e8eaf6",
        fontsize=15,
        fontweight="bold",
        pad=12,
    )
    _save(fig, "07_fhe_pipeline.png")


def plot_confusion_matrix(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    n_batches: int = 20,
) -> None:
    """
    Compute and visualise a 10×10 confusion matrix on the test set.

    Args:
        model:      Trained model.
        test_loader:Test DataLoader.
        n_batches:  Number of batches to evaluate (full test ≈ 157 batches).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    conf_mat = np.zeros((10, 10), dtype=int)

    with torch.no_grad():
        for batch_i, (images, labels) in enumerate(test_loader):
            if batch_i >= n_batches:
                break
            preds = model(images.to(device)).argmax(dim=1).cpu().numpy()
            for t, p in zip(labels.numpy(), preds):
                conf_mat[t, p] += 1

    # Row-normalise
    conf_norm = conf_mat.astype(float) / conf_mat.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(11, 9), facecolor="#0f1117")
    cmap = LinearSegmentedColormap.from_list(
        "fhe", ["#0f1117", "#1a3a6e", "#1565c0", "#42a5f5", "#e3f2fd"]
    )
    im = ax.imshow(conf_norm, cmap=cmap, vmin=0, vmax=1)

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(
        CIFAR10_CLASSES, rotation=45, ha="right", color="#c0c8e8", fontsize=9
    )
    ax.set_yticklabels(CIFAR10_CLASSES, color="#c0c8e8", fontsize=9)
    ax.set_xlabel("Predicted", color="#c0c8e8")
    ax.set_ylabel("True", color="#c0c8e8")
    ax.set_title(
        "Confusion Matrix (Normalised)", color="#e8eaf6", fontsize=14, fontweight="bold"
    )

    # Annotate cells with percentage
    for i in range(10):
        for j in range(10):
            val = conf_norm[i, j]
            ax.text(
                j,
                i,
                f"{val * 100:.0f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="#ffffff" if val < 0.5 else "#0f1117",
            )

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(colors="#c0c8e8")
    _save(fig, "08_confusion_matrix.png")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        7. METRICS SUMMARY                                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


def compute_metrics(
    results: dict,
    history: dict[str, list[float]],
) -> None:
    """
    Print a consolidated metrics report to stdout.

    Metrics reported:
      - Best test accuracy (from training history)
      - Per-sample plaintext FC accuracy (square activation, not ReLU)
      - FHE accuracy (encrypted evaluation)
      - Plain ↔ FHE agreement rate
      - CKKS approximation stats (L2, cosine sim)
      - Latency overhead factor
    """
    print("\n" + "═" * 65)
    print("  CIFAR-10 FHE PROJECT — METRICS SUMMARY")
    print("═" * 65)

    best_test_acc = max(history["test_acc"]) * 100
    print(f"  {'Best test accuracy (ReLU, full test set)':<45} {best_test_acc:.2f}%")

    valid_idx = [i for i, p in enumerate(results["fhe_preds"]) if p >= 0]
    if not valid_idx:
        print("  No valid FHE results.")
        return

    plain_acc = (
        np.mean(
            [results["plain_preds"][i] == results["true_labels"][i] for i in valid_idx]
        )
        * 100
    )

    fhe_acc = (
        np.mean(
            [results["fhe_preds"][i] == results["true_labels"][i] for i in valid_idx]
        )
        * 100
    )

    agreement = (
        np.mean(
            [results["plain_preds"][i] == results["fhe_preds"][i] for i in valid_idx]
        )
        * 100
    )

    print(f"  {'Plaintext FC acc (square act, subset)':<45} {plain_acc:.2f}%")
    print(f"  {'FHE acc (square act, subset)':<45} {fhe_acc:.2f}%")
    print(f"  {'Plain ↔ FHE prediction agreement':<45} {agreement:.2f}%")

    # Approximation error
    l2_errs = []
    cos_sims = []
    for i in valid_idx:
        p = np.array(results["plain_logits"][i])
        f = np.array(results["fhe_logits"][i])
        if f is None:
            continue
        min_l = min(len(p), len(f))
        p, f = p[:min_l], f[:min_l]
        l2_errs.append(np.linalg.norm(p - f))
        denom = np.linalg.norm(p) * np.linalg.norm(f)
        cos_sims.append(float(np.dot(p, f) / (denom + 1e-12)))

    if l2_errs:
        print(f"  {'CKKS mean L₂ error (logits)':<45} {np.mean(l2_errs):.6f}")
        print(f"  {'CKKS mean cosine similarity':<45} {np.mean(cos_sims):.6f}")

    # Latency
    plain_ms = np.mean(results["plain_times"]) * 1000
    fhe_s = np.nanmean(results["fhe_times"])
    overhead = fhe_s / (plain_ms / 1000 + 1e-9)
    print(f"  {'Avg plaintext FC latency':<45} {plain_ms:.3f} ms")
    print(f"  {'Avg FHE FC latency':<45} {fhe_s:.3f} s")
    print(f"  {'FHE overhead factor':<45} ×{overhead:,.0f}")

    print("═" * 65 + "\n")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        8. MAIN                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝


def main() -> None:
    """
    Orchestrate the full CIFAR-10 FHE experiment:

    1. Load CIFAR-10 data
    2. Build & train a compact CNN
    3. Visualise training history, filters, activation maps, confusion matrix
    4. Run FHE inference (plaintext backbone + encrypted FC layers)
    5. Visualise FHE comparison, pipeline diagram, approximation errors
    6. Print metrics summary
    """
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    # ── 1. Data ───────────────────────────────────────────────────────────────
    train_loader, test_loader = load_cifar10(batch_size=BATCH_SIZE)

    # ── 2. Model ──────────────────────────────────────────────────────────────
    model = build_model(num_classes=10)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Model parameters: {n_params:,}")

    # ── 3. Train ──────────────────────────────────────────────────────────────
    history = train_model(model, train_loader, test_loader, epochs=EPOCHS)

    # ── 4. Training visualisations ────────────────────────────────────────────
    log.info("Generating training visualisations …")
    plot_training_history(history)
    plot_conv_filters(model)
    plot_activation_maps(model, test_loader)
    plot_class_accuracy(model, test_loader)
    plot_confusion_matrix(model, test_loader)

    # ── 5. FHE inference ──────────────────────────────────────────────────────
    results = run_fhe_inference(model, test_loader, n_samples=N_FHE_SAMPLES)

    # ── 6. FHE visualisations ─────────────────────────────────────────────────
    log.info("Generating FHE visualisations …")
    plot_fhe_pipeline_diagram()
    plot_fhe_comparison(results)
    plot_fhe_error_analysis(results)

    # ── 7. Metrics summary ────────────────────────────────────────────────────
    compute_metrics(results, history)

    log.info(f"All outputs saved to: {Path(OUTPUT_DIR).resolve()}")
    log.info("Done.")


if __name__ == "__main__":
    main()
