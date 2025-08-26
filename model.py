import torch
import torch.nn as nn
import torch.nn.functional as F

from feature_extractors import MFCCDoubleDelta, Wav2Vec2_XLSR, Wav2Vec2Encoder, EmoWav2VecEncoder, Emotion2VecEncoder, WavLMEncoder, UnispeevchSATEncoder

class EmoDeepfakeDetector(nn.Module):
    def __init__(self, emo_model_name, df_model_name, dropout_v, device: str = "cuda"):
        super(EmoDeepfakeDetector, self).__init__()
        self.emo_model_name = emo_model_name
        self.df_model_name = df_model_name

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
                self.df_size = 1024 # T x 1024
                self.df_model = Wav2Vec2Encoder(device=device)
            case "wav2vec-xlsr":
                self.df_size = 1024
                self.df_model = Wav2Vec2_XLSR(device=device)
            case "wavlm":
                self.df_size = 768 # T x 768
                self.df_model = WavLMEncoder(device=device)
            case "unispeech-sat":
                self.df_size = 768  # T x 768
                self.df_model = UnispeevchSATEncoder(device=device)
            case "lfcc":
                self.df_size = 60  # T x 20 x 3 (lfcc + delta lfcc + delta delta lfcc)
                self.df_model = MFCCDoubleDelta(device=device)
            case _:
                raise ValueError(f"Invalid deepfake detection model name: {df_model_name}")

        self.head = nn.Sequential (
            nn.Linear(self.df_size, 1024),
            nn.ReLU(),
            nn.Dropout(dropout_v),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout_v),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_v),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

        self.emo_projection = nn.Linear(self.emo_size, self.df_size)

        self.cross_attention = nn.MultiheadAttention(embed_dim=self.df_size // 4, num_heads=1, batch_first=True,
                                                     dropout=dropout_v)

        self.dropout = nn.Dropout(dropout_v)


    def forward(self, wav):

        emo_embd = self.emo_model(wav)
        df_embd = self.df_model(wav)

        emo_embd = F.normalize(emo_embd, p=2, dim=1)
        df_embd = F.normalize(df_embd, p=2, dim=1)

        # Cross-attention
        # Q, K, V
        emo_embd = self.emo_projection(emo_embd)
        emo_embd = emo_embd.view(emo_embd.shape[0], 4, self.df_size // 4)
        df_embd = df_embd.view(emo_embd.shape[0], 4, self.df_size // 4)

        embd, attn_output_weights = self.cross_attention(df_embd, emo_embd, emo_embd)
        embd = embd.reshape(emo_embd.shape[0], self.df_size)

        x = self.head(embd)

        return x
