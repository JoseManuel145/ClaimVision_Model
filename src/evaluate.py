import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from torchvision.utils import make_grid


def compute_reconstruction_metrics(model, val_loader, device):
    model.eval()
    criterion = nn.MSELoss()
    mse_list = []
    psnr_list = []
    ssim_list = []

    with torch.no_grad():
        for images, *_ in val_loader:
            images = images.to(device)
            recon = model(images)
            mse = ((recon - images) ** 2).view(images.size(0), -1).mean(dim=1)
            mse_list.append(mse.cpu())

            psnr = 20 * torch.log10(1.0 / torch.sqrt(mse + 1e-8))
            psnr_list.append(psnr.cpu())

            a = images.cpu().numpy()
            b = recon.cpu().numpy()
            for i in range(images.size(0)):
                ai = a[i].transpose(1, 2, 0)
                bi = b[i].transpose(1, 2, 0)
                ssim_val = _ssim(ai, bi)
                ssim_list.append(ssim_val)

    mse_all = torch.cat(mse_list)
    psnr_all = torch.cat(psnr_list)

    return {
        "mse_mean": mse_all.mean().item(),
        "mse_std": mse_all.std().item(),
        "psnr_mean": psnr_all.mean().item(),
        "psnr_std": psnr_all.std().item(),
        "ssim_mean": float(np.mean(ssim_list)),
        "ssim_std": float(np.std(ssim_list)),
    }


def plot_reconstructions(model, val_loader, device, num_samples=8, save_path=None):
    model.eval()
    images, *_ = next(iter(val_loader))
    images = images[:num_samples].to(device)

    with torch.no_grad():
        recon = model(images)

    images = images.cpu()
    recon = recon.cpu()

    fig, axes = plt.subplots(2, num_samples, figsize=(num_samples * 2, 4))
    for i in range(num_samples):
        img = images[i].permute(1, 2, 0).numpy()
        rec = recon[i].permute(1, 2, 0).numpy()
        axes[0, i].imshow(img)
        axes[0, i].axis("off")
        axes[1, i].imshow(rec)
        axes[1, i].axis("off")

    axes[0, 0].set_ylabel("Original", fontsize=12)
    axes[1, 0].set_ylabel("Reconstruida", fontsize=12)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


def plot_loss_curves(history, save_path=None):
    fig, ax = plt.subplots(figsize=(8, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="Train Loss", alpha=0.8)
    ax.plot(epochs, history["val_loss"], label="Val Loss", alpha=0.8)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Curvas de Pérdida del Autoencoder")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return fig


def _ssim(img1, img2, C1=0.01, C2=0.03):
    mu1 = img1.mean()
    mu2 = img2.mean()
    sigma1 = img1.var()
    sigma2 = img2.var()
    sigma12 = ((img1 - mu1) * (img2 - mu2)).mean()
    numerator = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1 ** 2 + mu2 ** 2 + C1) * (sigma1 + sigma2 + C2)
    return (numerator / (denominator + 1e-8)).mean()
