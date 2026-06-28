import torch
import torch.nn as nn


def _compute_conv_output_size(size, n_layers):
    return size // (2 ** n_layers)


class Encoder(nn.Module):
    def __init__(self, latent_dim=128, channels=(32, 64, 128, 256), img_size=224):
        super().__init__()
        modules = []
        in_c = 3
        for out_c in channels:
            modules.extend([
                nn.Conv2d(in_c, out_c, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            ])
            in_c = out_c

        self.conv = nn.Sequential(*modules)
        self._h = _compute_conv_output_size(img_size, len(channels))
        flat_dim = channels[-1] * self._h * self._h

        self.fc = nn.Sequential(
            nn.Linear(flat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, latent_dim),
        )
        self.latent_dim = latent_dim
        self._flat_dim = flat_dim

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class Decoder(nn.Module):
    def __init__(self, latent_dim=128, channels=(256, 128, 64, 32), img_size=224):
        super().__init__()
        self._h = _compute_conv_output_size(img_size, len(channels))
        flat_dim = channels[0] * self._h * self._h

        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, flat_dim),
            nn.ReLU(inplace=True),
        )
        self._flat_dim = flat_dim

        modules = []
        in_c = channels[0]
        for out_c in channels[1:]:
            modules.extend([
                nn.ConvTranspose2d(in_c, out_c, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            ])
            in_c = out_c
        modules.append(
            nn.ConvTranspose2d(in_c, 3, kernel_size=4, stride=2, padding=1)
        )
        modules.append(nn.Sigmoid())
        self.deconv = nn.Sequential(*modules)

    def forward(self, z):
        x = self.fc(z)
        x = x.view(x.size(0), -1, self._h, self._h)
        x = self.deconv(x)
        return x


class Autoencoder(nn.Module):
    def __init__(self, latent_dim=128, channels=(32, 64, 128, 256), img_size=224):
        super().__init__()
        self.encoder = Encoder(latent_dim, channels, img_size)
        self.decoder = Decoder(latent_dim, channels[::-1], img_size)

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon
