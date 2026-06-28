import torch
import torch.nn as nn
from pathlib import Path
import json


def train_autoencoder(model, train_loader, val_loader, cfg, device):
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.autoencoder["learning_rate"])
    criterion = nn.MSELoss()
    models_dir = Path(cfg.models_dir)

    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, cfg.autoencoder["epochs"] + 1):
        model.train()
        train_loss = 0
        for images, *_ in train_loader:
            images = images.to(device)
            recon = model(images)
            loss = criterion(recon, images)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, *_ in val_loader:
                images = images.to(device)
                recon = model(images)
                loss = criterion(recon, images)
                val_loss += loss.item() * images.size(0)

        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch {epoch:3d}/{cfg.autoencoder['epochs']}  "
            f"Train: {train_loss:.6f}  Val: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), models_dir / "autoencoder_best.pth")
        else:
            patience_counter += 1
            if patience_counter >= cfg.autoencoder["early_stop_patience"]:
                print(f"Early stopping at epoch {epoch}")
                break

    with open(models_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    return history
