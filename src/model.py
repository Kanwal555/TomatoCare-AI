import torch
import torch.nn as nn


class TomatoCNN(nn.Module):
    """Apna CNN: 4 conv blocks + classifier. Input [B, 3, 128, 128] -> Output [B, 10]."""

    def __init__(self, num_classes=10, dropout=0.3):
        super().__init__()

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),  # features nikalta hai, size same
                nn.BatchNorm2d(out_ch),                              # training stable karta hai
                nn.ReLU(),                                           # non-linearity
                nn.MaxPool2d(2),                                     # height/width aadhi
            )

        self.features = nn.Sequential(
            conv_block(3, 32),     # [B,   3, 128, 128] -> [B,  32, 64, 64]
            conv_block(32, 64),    #                    -> [B,  64, 32, 32]
            conv_block(64, 128),   #                    -> [B, 128, 16, 16]
            conv_block(128, 256),  #                    -> [B, 256,  8,  8]
            nn.AdaptiveAvgPool2d(1),                     # -> [B, 256,  1,  1]
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),                  # -> [B, 256]
            nn.Linear(256, 128),           # -> [B, 128]
            nn.ReLU(),
            nn.Dropout(dropout),           # overfitting kam karta hai
            nn.Linear(128, num_classes),   # -> [B, 10]  (raw logits, softmax nahi)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


if __name__ == "__main__":
    # shape trace: ek fake batch ko layer by layer guzaro
    model = TomatoCNN()
    x = torch.randn(32, 3, 128, 128)
    print("Input:", tuple(x.shape))
    for layer in model.features:
        x = layer(x)
        print(f"{layer.__class__.__name__:<18} -> {tuple(x.shape)}")
    for layer in model.classifier:
        x = layer(x)
        print(f"{layer.__class__.__name__:<18} -> {tuple(x.shape)}")
    params = sum(p.numel() for p in model.parameters())
    print("Total parameters:", params)