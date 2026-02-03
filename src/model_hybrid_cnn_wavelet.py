import torch
import torch.nn as nn

class HybridCNNWavelet(nn.Module):
    def __init__(self, wavelet_dim=20, num_classes=2, img_size=64):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1,3,img_size,img_size)
            feat = self.cnn(dummy)
            self.cnn_dim = feat.view(1,-1).shape[1]

        self.fc_cnn = nn.Sequential(
            nn.Linear(self.cnn_dim, 256),
            nn.ReLU(), nn.Dropout(0.5)
        )

        self.classifier = nn.Sequential(
            nn.Linear(256 + wavelet_dim, 128),
            nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, img, wave):
        x = self.cnn(img)
        x = x.view(x.size(0), -1)
        x = self.fc_cnn(x)
        fused = torch.cat([x, wave], dim=1)
        return self.classifier(fused)
