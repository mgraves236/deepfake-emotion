import torch
import torch.nn as nn
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from torch import Tensor
from transformers import AutoFeatureExtractor, AutoModel, Wav2Vec2BertModel, Wav2Vec2FeatureExtractor

from utils import suppress_output
from encoders.rawnet2 import RawNet
from encoders.assist import W2V2Bert_AASIST, W2V2Bert_AASIST_HiddenStates
from copy import deepcopy

class Wav2Vec2BERT(nn.Module):
    def __init__(self, freeze_encoder: bool = True, device: str = "cuda"):
        super().__init__()
        self.model = Wav2Vec2BertModel.from_pretrained("facebook/w2v-bert-2.0")
        self.model.to(device)
        self.preprocessor = AutoFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0")
        self.freeze_encoder = freeze_encoder
        self.device = device

        if self.freeze_encoder:
            for p in self.model.parameters():
                p.requires_grad_(False)

    def forward(self, x: Tensor, sample_rate: int = 16_000):
        x_pp = self.preprocessor(x.cpu().numpy(), sampling_rate=sample_rate, return_tensors="pt")
        x_pp = x_pp.to(self.device)
        # self.model.to(device)
        x = self.model(**x_pp)
        return x.last_hidden_state

    @property
    def output_dim(self) -> int:
        return self.model.config.hidden_size


class RawNet2Encoder(nn.Module):
    def __init__(self, freeze_feature_extractor: bool = True,  checkpoint_path: str = '', device: str = "cuda"):
        super().__init__()
        self.device = device
        self.freeze_feature_extractor = freeze_feature_extractor

        RAW_NET_CONFIG = {
            "nb_samp": 64600,
            "first_conv": 1024,  # no. of filter coefficients
            "in_channels": 1,  # no. of filters channel in residual blocks
            "filts": [20, [20, 20], [20, 128], [128, 128]],
            "blocks": [2, 4],
            "nb_fc_node": 1024,
            "gru_node": 1024,
            "nb_gru_layer": 3,
            "nb_classes": 1,
        }
        self.model = RawNet(deepcopy(RAW_NET_CONFIG), device=device)
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])

        if self.freeze_feature_extractor:
            for p in self.model.parameters():
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor):

        x = x.to(self.device)
        emb, out = self.model(x)
        return emb


class W2VBertAssistEncoder(nn.Module):
    def __init__(self, freeze_feature_extractor: bool = True,  checkpoint_path: str = '', device: str = "cuda"):
        super().__init__()
        self.device = device
        self.freeze_feature_extractor = freeze_feature_extractor

        self.model = W2V2Bert_AASIST(freeze_encoder = self.freeze_feature_extractor, device=device)
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])

        if self.freeze_feature_extractor:
            for p in self.model.parameters():
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor):

        x = x.to(self.device)
        emb, out = self.model(x)
        return emb


class W2VBertAssistEncoder_HiddenStates(nn.Module):
    def __init__(self, freeze_feature_extractor: bool = True,  checkpoint_path: str = '', device: str = "cuda", n: int = 4):
        super().__init__()
        self.device = device
        self.freeze_feature_extractor = freeze_feature_extractor
        self.n = n
        self.model = W2V2Bert_AASIST_HiddenStates(freeze_encoder = self.freeze_feature_extractor, device=device, n = self.n)
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])

        if self.freeze_feature_extractor:
            for p in self.model.parameters():
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor):

        x = x.to(self.device)
        hs = self.model(x)

        return hs


class EmoWav2VecEncoder(nn.Module):
    def __init__(self, freeze_feature_extractor: bool = True, device: str = "cuda"):
        super().__init__()
        self.device = device

        self.model = AutoModel.from_pretrained("harshit345/xlsr-wav2vec-speech-emotion-recognition")
        self.model.to(device)
        self.preprocessor = Wav2Vec2FeatureExtractor.from_pretrained(
            "harshit345/xlsr-wav2vec-speech-emotion-recognition"
        )
        self.freeze_feature_extractor = freeze_feature_extractor
        if self.freeze_feature_extractor:
            for p in self.model.parameters():
                p.requires_grad_(False)
        self.model.to(self.device)

    def forward(self, x: torch.Tensor, sr: int = 16_000):
        if x.ndim == 3:  # (b,1,t ) -> (b,t)
            x = x.squeeze(1)

        x = self.preprocessor(
            x.cpu().numpy(),
            sampling_rate=sr,
            return_tensors="pt",
        ).input_values
        x = x.to(self.device)
        x = self.model(x).last_hidden_state
        return x


class Emotion2VecEncoder(nn.Module):
    def __init__(self, freeze_feature_extractor: bool = True, device: str = "cuda"):
        super().__init__()
        self.device = device

        self.model = pipeline(task=Tasks.emotion_recognition, model="iic/emotion2vec_base", device="cuda")
        self.freeze_feature_extractor = freeze_feature_extractor

    def forward(self, x: torch.Tensor, sr: int = 16_000):
        if x.ndim == 3:  # (b,1,t ) -> (b,t)
            x = x.squeeze(1)

        with suppress_output():
            inputs_processed = torch.clone(x)
            inputs_processed = list(inputs_processed)
            outputs = self.model(input=inputs_processed, granularity="utterance", extract_embedding=True)
        emb = []
        for output in outputs:
            emb.append(torch.tensor(output["feats"]))
        x = torch.stack(emb)

        return x
