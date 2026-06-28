import torch
import numpy as np
import pandas as pd
from pathlib import Path


def extract_latent_vectors(model, loader, device):
    model.eval()
    vectors = []
    filenames = []
    labels = []

    with torch.no_grad():
        for images, lbls, fnames in loader:
            images = images.to(device)
            z = model(images)
            vectors.append(z.cpu().numpy())
            filenames.extend(fnames)
            labels.extend(lbls.numpy())

    X = np.vstack(vectors)
    df = pd.DataFrame({
        "filename": filenames,
        "label": labels,
    })
    return X, df
