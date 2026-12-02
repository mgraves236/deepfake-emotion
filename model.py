import torch.nn as nn
import torch.nn.functional as F
import torch
from encoders.feature_extractors import (EmoWav2VecEncoder, Emotion2VecEncoder,
                                         MFCCDoubleDelta, UnispeevchSATEncoder,
                                         Wav2Vec2_XLSR, Wav2Vec2Encoder,
                                         WavLMEncoder, RawNet2Encoder, W2VBertAssistEncoder,
                                         W2VBertAssistEncoder_HiddenStates)

from utils import CrossBottleneckAttn1D


class CrossAttentionFusion(nn.Module):
    def __init__(self, emo_size, df_size, dropout_v):
        super().__init__()
        self.emo_size = emo_size
        self.df_size = df_size
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=df_size // 4, num_heads=1, batch_first=True, dropout=dropout_v
        )

    def forward(self, emo_emb, df_emb):
        # Cross-attention
        # Q, K, V
        emo_emb = self.emo_projection(emo_emb)
        emo_emb = emo_emb.view(emo_emb.shape[0], 4, self.df_size // 4)
        df_emb = df_emb.view(emo_emb.shape[0], 4, self.df_size // 4)

        emb, attn_output_weights = self.cross_attention(df_emb, emo_emb, emo_emb)
        emb = emb.reshape(emo_emb.shape[0], self.df_size)
        return emb


class ConcatFusion(nn.Module):
    def __init__(self, emo_size, df_size):
        super().__init__()
        self.emo_size = emo_size
        self.df_size = df_size
        self.concat_project = nn.Linear(emo_size + df_size, df_size)

    def forward(self, emo_emb, df_emb):
        emb = torch.cat((emo_emb, df_emb), dim=1)
        emb = self.concat_project(emb)
        return emb


class ConcatAddFusion(nn.Module):
    def __init__(self, emo_size, df_size):
        super().__init__()
        self.emo_size = emo_size
        self.df_size = df_size
        self.emo_projection = nn.Linear(emo_size, df_size)

    def forward(self, emo_emb, df_emb):
        emo_emb = self.emo_projection(emo_emb)
        emb = emo_emb + df_emb
        return emb


class ConcatAddAlphaFusion(nn.Module):
    def __init__(self, emo_size, df_size):
        super().__init__()
        self.emo_size = emo_size
        self.df_size = df_size
        self.emo_projection = nn.Linear(emo_size, df_size)
        self.alpha = nn.Parameter(torch.tensor(0.05))

    def forward(self, emo_emb, df_emb):
        emo_emb = self.emo_projection(emo_emb)
        emb = self.alpha * emo_emb + (1 - self.alpha) * df_emb
        return emb


class GateFusion(nn.Module):
    def __init__(self, emo_size, df_size):
        super().__init__()
        self.emo_size = emo_size
        self.df_size = df_size
        self.emo_projection = nn.Linear(emo_size, df_size)
        self.gate_layer = nn.Linear(2 * df_size, df_size)

    def forward(self, emo_emb, df_emb):
        emo_emb = self.emo_projection(emo_emb)
        gate_input = torch.cat((emo_emb, df_emb), dim=1)
        # Feature-wise gate
        gate = torch.sigmoid(self.gate_layer(gate_input))
        emb = gate * emo_emb + (1 - gate) * df_emb
        return emb


class CoAttentionFusion(nn.Module):
    def __init__(self, emo_size, df_size, dropout_v):
        super().__init__()
        self.emo_size = emo_size
        self.df_size = df_size

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.df_size // 4, num_heads=1, batch_first=True, dropout=dropout_v
        )
        self.emo_projection = nn.Linear(self.emo_size, self.df_size)

    def forward(self, emo_emb, df_emb):
        emo_emb = self.emo_projection(emo_emb)
        emo_emb = emo_emb.view(emo_emb.shape[0], 4, self.df_size // 4)
        df_emb = df_emb.view(emo_emb.shape[0], 4, self.df_size // 4)

        emo_to_df, _ = self.cross_attention(df_emb, emo_emb, emo_emb)
        df_to_emo, _ = self.cross_attention(emo_emb, df_emb, df_emb)
        emb = emo_to_df + df_to_emo
        emb = emb.reshape(emo_emb.shape[0], self.df_size)
        return emb


class FilmFusion(nn.Module):
    def __init__(self, emo_size, df_size):
        super().__init__()
        self.emo_size = emo_size
        self.df_size = df_size
        self.film_gen = nn.Linear(self.emo_size, 2 * self.df_size)

    def forward(self, emo_emb, df_emb):
        gamma_beta = self.film_gen(emo_emb)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        return gamma * df_emb + beta


class MivoloFusion(nn.Module):
    def __init__(self, emo_size, df_size):
        super().__init__()
        self.emo_size = emo_size
        self.df_size = df_size

        self.proj1 = nn.Conv1d(
            1, 64, kernel_size=3, stride=2
        )
        self.proj2 = nn.Conv1d(
            1, 64, kernel_size=3, stride=2
        )
        self.mivolo_layer = CrossBottleneckAttn1D(dim=64, feat_size=(self.df_size - 1) // 2)
        self.proj3 = nn.Linear((self.df_size - 1) // 2, self.df_size)
        self.emo_projection = nn.Linear(self.emo_size, self.df_size)

    def forward(self, emo_emb, df_emb):
        df_emb = df_emb.unsqueeze(1)  # B, 1024 -> B, 1, 1024
        emo_emb = emo_emb.unsqueeze(1)  # B, 1024 -> B, 1, 1024
        emo_emb = self.emo_projection(emo_emb)
        df_emb_proj = self.proj1(df_emb)  # B, 64, 511
        emo_emb_proj = self.proj2(emo_emb)  # B, 64, 511
        x = torch.cat((df_emb_proj, emo_emb_proj), dim=1)
        emb = self.mivolo_layer(x)  # B, 64, 511
        emb = emb.mean(dim=1)
        emb = emb.unsqueeze(1)
        emb = self.proj3(emb)
        emb = emb.squeeze(1)
        return emb


class ConditionedResidualFusion(nn.Module):
    def __init__(self, emo_size, df_size, dropout_v):
        super().__init__()
        self.emo_size = emo_size
        self.df_size = df_size

        self.dim_size = 32
        self.emo_projection_compress = nn.Sequential(
            nn.LayerNorm(self.emo_size),
            nn.Linear(self.emo_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout_v),
            nn.Linear(128, self.dim_size)
        )

        self.mlp = nn.Sequential(
            nn.Linear(self.df_size + self.dim_size, self.df_size),
            nn.ReLU(),
            nn.Dropout(dropout_v),
            nn.Linear(self.df_size, self.df_size)
        )

        self.gate_n = nn.Linear(self.df_size + self.dim_size, 1)

        self.norm = nn.LayerNorm(self.df_size + self.dim_size)

    def forward(self, emo_emb, df_emb):
        emo_emb = self.emo_projection_compress(emo_emb)
        z = torch.cat([df_emb, emo_emb], dim=1)
        z = self.norm(z)

        h = self.mlp(z)
        alpha = torch.sigmoid(self.gate_n(z))  # [B, 1]
        emb = df_emb + alpha * h[:, :df_emb.size(1)]

        return emb



class EmoDeepfakeDetector(nn.Module):
    def __init__(self, fusion : str, emo_model_name: str, df_model_name: str, dropout_v: float, device: str = "cuda", checkpoint_path = ''):
        super().__init__()
        self.emo_model_name = emo_model_name
        self.df_model_name = df_model_name
        self.device = device
        self.fusion = fusion

        # Emotion recognition model
        match emo_model_name:
            case "emotion2vec":
                self.emo_size = 768
                self.emo_model = Emotion2VecEncoder(device=device)
            case "wav2vec":
                self.emo_size = 1024  # T x 1024
                self.emo_model = EmoWav2VecEncoder(device=device)
            case _:
                raise ValueError(f"Invalid emotion model name: {emo_model_name}")

        # Deepfake detection model
        match df_model_name:
            case "wav2vec":
                self.df_size = 1024  # T x 1024
                self.df_model = Wav2Vec2Encoder(device=device)
            case "wav2vec-xlsr":
                self.df_size = 1024
                self.df_model = Wav2Vec2_XLSR(device=device)
            case "wavlm":
                self.df_size = 768  # T x 768
                self.df_model = WavLMEncoder(device=device)
            case "unispeech-sat":
                self.df_size = 768  # T x 768
                self.df_model = UnispeevchSATEncoder(device=device)
            case "lfcc":
                self.df_size = 60  # T x 20 x 3 (lfcc + delta lfcc + delta delta lfcc)
                self.df_model = MFCCDoubleDelta(device=device)
            case "rawnet2":
                self.df_size = 1024  # 1024
                self.df_model = RawNet2Encoder(checkpoint_path=checkpoint_path, device=device)
            case "rawnet2-rawboost":
                self.df_size = 1024  # 1024
                self.df_model = RawNet2Encoder(checkpoint_path=checkpoint_path, device=device)
            case "wav2vec-bert-assist":
                self.df_size = 160
                self.df_model = W2VBertAssistEncoder(checkpoint_path=checkpoint_path, device=device)
                # for p in self.df_model.parameters():
                #     p.requires_grad_(True)
            case "wav2vec-bert-assist-n":
                self.df_size = 1024
                self.df_model = W2VBertAssistEncoder_HiddenStates(checkpoint_path=checkpoint_path, device=device, n = 4)
            case _:
                raise ValueError(f"Invalid deepfake detection model name: {df_model_name}")

        self.head = nn.Sequential(
            nn.Linear(self.df_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout_v),
            nn.Linear(128, 1),
        )

        self.fusion = nn.ModuleDict({
            "concat": ConcatFusion(self.emo_size, self.df_size),
            "concat-add": ConcatAddFusion(self.emo_size, self.df_size),
            "concat-add-alpha": ConcatAddAlphaFusion(self.emo_size, self.df_size),
            "gate": GateFusion(self.emo_size, self.df_size),
            "crossattention": CrossAttentionFusion(self.emo_size, self.df_size, dropout_v),
            "coattention": CoAttentionFusion(self.emo_size, self.df_size, dropout_v),
            "film": FilmFusion(self.emo_size, self.df_size),
            "mivolo": MivoloFusion(self.emo_size, self.df_size),
            "conditioned-residual": ConditionedResidualFusion( self.emo_size, self.df_size, dropout_v),
        })
        self.fusion_module = self.fusion[fusion]

    def forward(self, wav):

        with torch.no_grad():
            emo_emb = self.emo_model(wav).to(self.device)
            df_emb = self.df_model(wav).to(self.device)
        if emo_emb.dim() == 3:
            emo_emb = emo_emb.mean(dim=1)
        if df_emb.dim() == 3:
            df_emb = df_emb.mean(dim=1)

        if self.fusion != "mivolo":
            emo_emb = F.normalize(emo_emb, p=2, dim=1)
            df_emb = F.normalize(df_emb, p=2, dim=1)

        emb = self.fusion_module(emo_emb, df_emb)
        x = self.head(emb)
        return x, emb




if __name__ == "__main__":
    model = EmoDeepfakeDetector(fusion="mivolo", emo_model_name="wav2vec", df_model_name="wav2vec", dropout_v=0.5, device="cpu")
    print(model)
    print(model.forward(torch.randn(1, 16000)))