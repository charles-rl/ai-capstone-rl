import argparse
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
import wandb

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from ppo_atari_with_eval import CNNBase  # pyright: ignore[reportMissingImports]
SimCLRModel = CNNBase  # Using the same CNN architecture for SimCLR encoder


DEFAULT_DATASET_PATH = "/home/mses101137/charles/ai-capstone-rl/cleanrl/datasets/breakout_rgb_dataset.npy"


@dataclass
class TrainConfig:
    dataset_path: str = DEFAULT_DATASET_PATH
    output_dir: str = "./models"
    checkpoint_name: str = "atari_simclr_cnn.pt"
    batch_size: int = 256
    epochs: int = 100
    learning_rate: float = 3e-4
    weight_decay: float = 1e-6
    temperature: float = 0.5
    num_workers: int = 4
    seed: int = 1
    image_size: int = 84
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    save_every_epochs: int = 0
    # Add these two fields:
    track: bool = True
    wandb_project_name: str = "NYCU-AI-Capstone-Project3"


class AtariFrameDataset(Dataset):
    def __init__(self, dataset_path: str, transform=None):
        self.dataset_path = dataset_path
        self.frames = np.load(dataset_path, mmap_mode="r")
        self.transform = transform

    def __len__(self):
        return int(self.frames.shape[0])

    def __getitem__(self, index):
        frame = np.asarray(self.frames[index], dtype=np.uint8)
        image = Image.fromarray(frame)
        if self.transform is None:
            return image
        return self.transform(image)


class SimCLRTransform:
    def __init__(self, transform_pipeline):
        self.transform_pipeline = transform_pipeline

    def __call__(self, image):
        return self.transform_pipeline(image), self.transform_pipeline(image)


class AtariViewTransform:
    def __init__(self, image_size: int = 84):
        jitter_strength = 0.4
        self.pipeline = T.Compose(
            [
                T.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(0.9, 1.1)),
                T.RandomApply(
                    [T.ColorJitter(0.8 * jitter_strength, 0.8 * jitter_strength, 0.8 * jitter_strength, 0.2 * jitter_strength)],
                    p=0.8,
                ),
                T.RandomGrayscale(p=0.2),
                T.RandomHorizontalFlip(p=0.5),
                T.ToTensor(),
                T.Grayscale(num_output_channels=1),
                T.Lambda(lambda x: x.repeat(4, 1, 1)),
            ]
        )

    def __call__(self, image):
        return self.pipeline(image)
    
    
# Create a wrapper that matches your training script's expectations
class SimCLRWrapper(nn.Module):
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        # Projector head mapping 512-dim features to 128-dim projection space

    def forward(self, x):
        h = self.encoder(x)      # Output of CNNBase (512,)
        return h, h

class NTXentLoss(nn.Module):
    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2):
        batch_size = z1.size(0)
        device = z1.device
        
        # --- CRITICAL FIX: L2 Normalize the projections along the feature dimension ---
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
        
        representations = torch.cat([z1, z2], dim=0)
        similarity = torch.matmul(representations, representations.T) / self.temperature

        mask = torch.eye(2 * batch_size, device=device, dtype=torch.bool)
        similarity = similarity.masked_fill(mask, -float("inf"))

        targets = torch.arange(batch_size, device=device)
        targets = torch.cat([targets + batch_size, targets], dim=0)
        loss = F.cross_entropy(similarity, targets)
        return loss


@torch.no_grad()
def encode_dataset_preview(model, loader, device, num_batches=1):
    model.eval()
    collected = []
    for batch_idx, (x1, _) in enumerate(loader):
        x1 = x1.to(device)
        h, z = model(x1)
        collected.append((h.mean().item(), z.norm(dim=1).mean().item()))
        if batch_idx + 1 >= num_batches:
            break
    model.train()
    return collected


def build_dataloader(dataset_path: str, batch_size: int, num_workers: int, image_size: int):
    train_transform = SimCLRTransform(AtariViewTransform(image_size=image_size))
    dataset = AtariFrameDataset(dataset_path, transform=train_transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )


def save_checkpoint(model, path: Path, config: TrainConfig, epoch: int, loss_value: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "loss": loss_value,
        "config": config.__dict__,
        "encoder_state_dict": model.encoder.state_dict(),
        "projector_state_dict": model.projector.state_dict(),
    }
    torch.save(payload, path)


def train(config: TrainConfig):
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    device = torch.device(config.device if torch.cuda.is_available() or config.device == "cpu" else "cpu")
    dataset_path = Path(config.dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    loader = build_dataloader(
        dataset_path=str(dataset_path),
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        image_size=config.image_size,
    )

    # Make sure to use the SimCLRWrapper fix we implemented earlier
    base_cnn = CNNBase()
    model = SimCLRWrapper(base_cnn).to(device)
    
    criterion = NTXentLoss(temperature=config.temperature)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    output_dir = Path(config.output_dir)
    checkpoint_path = output_dir / config.checkpoint_name
    best_loss = math.inf

    # Initialize wandb
    if config.track:
        wandb.init(
            project=config.wandb_project_name,
            config=config.__dict__,
            name=f"simclr-breakout-bs{config.batch_size}-lr{config.learning_rate}",
            save_code=True,
        )

    print(f"Dataset: {dataset_path}")
    print(f"Frames: {len(loader.dataset)}")
    print(f"Device: {device}")
    print(f"Batch size: {config.batch_size}")
    print(f"Epochs: {config.epochs}")
    print("Training SimCLR with CNNBase encoder...")

    global_step = 0  # Global step tracker for fine-grained logging

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0

        progress = tqdm(loader, desc=f"Epoch {epoch}/{config.epochs}", leave=False)
        for (x1, x2) in progress:
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            _, z1 = model(x1)
            _, z2 = model(x2)
            loss = criterion(z1, z2)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress.set_postfix(loss=f"{loss.item():.4f}")

            # Log step-level metrics to wandb
            if config.track:
                wandb.log({"loss/step": loss.item()}, step=global_step)
            global_step += 1

        avg_loss = running_loss / max(len(loader), 1)
        print(f"Epoch {epoch:03d} | loss={avg_loss:.4f}")

        # Log epoch-level metrics to wandb
        if config.track:
            wandb.log({"loss/epoch": avg_loss, "epoch": epoch}, step=global_step)

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(model, checkpoint_path, config, epoch, avg_loss)
            print(f"  saved best checkpoint -> {checkpoint_path}")
            if config.track:
                wandb.run.summary["best_loss"] = best_loss
        elif config.save_every_epochs > 0 and epoch % config.save_every_epochs == 0:
            periodic_path = output_dir / f"{checkpoint_path.stem}_epoch{epoch}.pt"
            save_checkpoint(model, periodic_path, config, epoch, avg_loss)

    print(f"Best loss: {best_loss:.4f}")
    print(f"Best checkpoint: {checkpoint_path}")

    # Finish wandb run
    if config.track:
        wandb.finish()


def parse_args():
    parser = argparse.ArgumentParser(description="Train a SimCLR encoder on collected Breakout frames")
    parser.add_argument("--dataset-path", type=str, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=str, default="./models")
    parser.add_argument("--checkpoint-name", type=str, default="atari_simclr_cnn.pt")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=84)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-every-epochs", type=int, default=0)
    parser.add_argument(
        "--track", 
        type=lambda x: bool(eval(x) if isinstance(x, str) else x), 
        default=True, 
        help="Whether to log metrics to Weights & Biases"
    )
    parser.add_argument(
        "--wandb-project-name", 
        type=str, 
        default="NYCU-AI-Capstone-Project3", 
        help="The wandb project name"
    )
    args = parser.parse_args()
    return TrainConfig(**vars(args))


if __name__ == "__main__":
    train(parse_args())
