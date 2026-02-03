# model_cnn_lstm.py
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


class CNNLSTMStreaming(nn.Module):
    """
    CNN (MobileNetV3 Small) + LSTM cho drowsiness detection.
    - Dùng cho CẢ training (chuỗi T frame) và realtime (forward_step từng frame).
    """

    def __init__(
        self,
        num_classes: int = 2,
        cnn_embed_dim: int = 128,
        lstm_hidden_dim: int = 128,
        lstm_num_layers: int = 1,
        bidirectional: bool = False,
        pretrained_backbone: bool = True,
    ):
        super().__init__()

        # ----- Backbone MobileNetV3 -----
        if pretrained_backbone:
            weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
            backbone = mobilenet_v3_small(weights=weights)
        else:
            backbone = mobilenet_v3_small(weights=None)

        # thay classifier cuối để cho ra embedding thay vì 1000 cls
        in_features = backbone.classifier[-1].in_features
        backbone.classifier[-1] = nn.Linear(in_features, cnn_embed_dim)

        self.backbone = backbone
        self.cnn_embed_dim = cnn_embed_dim

        # ----- LSTM -----
        self.lstm = nn.LSTM(
            input_size=cnn_embed_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

        lstm_out_dim = lstm_hidden_dim * (2 if bidirectional else 1)

        # ----- FC cuối -----
        self.fc_out = nn.Linear(lstm_out_dim, num_classes)

    # ---------- helper: CNN ----------
    def forward_cnn(self, x):
        """
        x: (B, 3, H, W)
        return: (B, cnn_embed_dim)
        """
        return self.backbone(x)

    # ---------- dùng cho TRAINING: chuỗi B,T,3,H,W ----------
    def forward(self, x_seq):
        """
        x_seq: (B, T, 3, H, W)
        return: logits (B, num_classes)
        """
        B, T, C, H, W = x_seq.shape
        x = x_seq.view(B * T, C, H, W)         # (B*T,3,H,W)

        feat = self.forward_cnn(x)             # (B*T, embed)
        feat = feat.view(B, T, -1)             # (B,T,embed)

        lstm_out, _ = self.lstm(feat)          # (B,T,H_lstm)
        last = lstm_out[:, -1, :]              # (B,H_lstm)

        logits = self.fc_out(last)             # (B,num_classes)
        return logits

    # ---------- dùng cho REALTIME: từng frame ----------
    def forward_step(self, x, hidden=None):
        """
        x: (B, 3, H, W)  (thường B=1)
        hidden: (h, c) hoặc None
        return: logits (B,num_classes), hidden mới
        """
        feat = self.forward_cnn(x)             # (B,embed)
        feat = feat.unsqueeze(1)               # (B,1,embed)

        lstm_out, hidden = self.lstm(feat, hidden)  # (B,1,H_lstm)
        last = lstm_out[:, -1, :]              # (B,H_lstm)

        logits = self.fc_out(last)             # (B,num_classes)
        return logits, hidden
