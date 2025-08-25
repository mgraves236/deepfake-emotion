import torch
import torch.nn as nn
import torch.nn.functional as F

class EmoDeepfakeDetector(nn.Module):
    def __init__(self, emo_model_name, df_model_name, dropout_v):
        super(EmoDeepfakeDetector, self).__init__()
        self.emo_model_name = emo_model_name
        self.df_model_name = df_model_name

        # Emotion recognition model
        if emo_model_name == "emotion2vec":
            self.emo_size = 768
        elif emo_model_name == "wav2vec":
            self.emo_size = 1024  # T x 1024
        # Deepfake detection model
        if df_model_name == "wav2vec":
            self.df_size = 1024
        if df_model_name == "wavlm" or df_model_name == "unispeech-sat":
            self.df_size = 768 # T x 768
        if df_model_name == "lfcc":
            self.df_size = 20  # T x 20


        self.head = nn.Sequential (
            nn.Linear(self.df_size, 1024),
            nn.ReLU(),
            nn.Dropout(dropout_v),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(dropout_v),
            nn.Linear(512, 256)
        )

        self.emo_projection = nn.Linear(self.emo_size, self.df_size)

        self.cross_attention = nn.MultiheadAttention(embed_dim=self.df_size // 4, num_heads=1, batch_first=True,
                                                     dropout=dropout_v)

        self.dropout = nn.Dropout(dropout_v)


    def forward(self, emo_embd, df_embd):

        emo_embd = F.normalize(emo_embd, p=2, dim=1)
        df_embd = F.normalize(df_embd, p=2, dim=1)

        # Cross-attention
        # Q, K, V
        emo_embd = self.emo_projection(emo_embd)
        emo_embd = emo_embd.view(emo_embd.shape[0], 4, self.df_size // 4)
        df_embd = df_embd.view(emo_embd.shape[0], 4, self.df_size // 4)

        embd, attn_output_weights = self.cross_attention(df_embd, emo_embd, emo_embd)
        embd = embd.reshape(emo_embd.shape[0], self.df_size)

        x1 = self.head(embd)

        return x1
