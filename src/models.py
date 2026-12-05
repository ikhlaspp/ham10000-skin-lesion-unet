import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    """
    Arsitektur U-Net Normal dan U-Net Reverse sesuai Bab III 3.5 (Tabel 3.3) pada resolusi asli 450 x 600:
      - Normal : Encoder [16, 32, 64, 128], Bottleneck 256, Decoder [128, 64, 32, 16] (1.940.817 param)
      - Reverse: Encoder [256, 128, 64, 32], Bottleneck 16, Decoder [32, 64, 128, 256] (3.706.497 param)
    Tanpa BatchNorm dan tanpa Dropout. Inisialisasi bobot GlorotUniform (Xavier uniform) + bias 0.
    Dilengkapi penyelarasan skip connection internal (_cat_align) menggunakan zero-padding 1 px pada
    decoder agar resolusi non-kelipatan-16 seperti 450 x 600 diproses langsung TANPA RESIZE.
    """

    def __init__(self, variant: str = "normal", in_channels: int = 1):
        super().__init__()
        variant = variant.lower()
        if variant == "normal":
            enc_f = [16, 32, 64, 128]
            bot_f = 256
            dec_f = [128, 64, 32, 16]
            self.model_name = "unet_normal"
        elif variant == "reverse":
            enc_f = [256, 128, 64, 32]
            bot_f = 16
            dec_f = [32, 64, 128, 256]
            self.model_name = "unet_reverse"
        else:
            raise ValueError(f"Unknown U-Net variant: {variant}")

        self.enc1 = ConvBlock(in_channels, enc_f[0])
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = ConvBlock(enc_f[0], enc_f[1])
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = ConvBlock(enc_f[1], enc_f[2])
        self.pool3 = nn.MaxPool2d(2, 2)
        self.enc4 = ConvBlock(enc_f[2], enc_f[3])
        self.pool4 = nn.MaxPool2d(2, 2)

        self.bottleneck = ConvBlock(enc_f[3], bot_f)

        self.up1 = nn.ConvTranspose2d(bot_f, dec_f[0], kernel_size=2, stride=2, bias=True)
        self.dec1 = ConvBlock(dec_f[0] + enc_f[3], dec_f[0])

        self.up2 = nn.ConvTranspose2d(dec_f[0], dec_f[1], kernel_size=2, stride=2, bias=True)
        self.dec2 = ConvBlock(dec_f[1] + enc_f[2], dec_f[1])

        self.up3 = nn.ConvTranspose2d(dec_f[1], dec_f[2], kernel_size=2, stride=2, bias=True)
        self.dec3 = ConvBlock(dec_f[2] + enc_f[1], dec_f[2])

        self.up4 = nn.ConvTranspose2d(dec_f[2], dec_f[3], kernel_size=2, stride=2, bias=True)
        self.dec4 = ConvBlock(dec_f[3] + enc_f[0], dec_f[3])

        self.out_conv = nn.Conv2d(dec_f[3], 1, kernel_size=1, padding=0, bias=True)
        self._init_glorot_uniform()

    def _init_glorot_uniform(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _cat_align(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        dy = skip.shape[2] - up.shape[2]
        dx = skip.shape[3] - up.shape[3]
        if dy != 0 or dx != 0:
            up = F.pad(up, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return torch.cat([up, skip], dim=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        b = self.bottleneck(self.pool4(e4))

        d1 = self.dec1(self._cat_align(self.up1(b), e4))
        d2 = self.dec2(self._cat_align(self.up2(d1), e3))
        d3 = self.dec3(self._cat_align(self.up3(d2), e2))
        d4 = self.dec4(self._cat_align(self.up4(d3), e1))

        # Mengembalikan logits (untuk BCEWithLogitsLoss yang stabil secara numerik)
        return self.out_conv(d4)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_unet(variant: str = "normal", in_channels: int = 1) -> UNet:
    return UNet(variant=variant, in_channels=in_channels)
