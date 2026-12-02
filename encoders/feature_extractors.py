import torch
import torch.nn as nn
import torchaudio
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from torch import Tensor
from transformers import (AutoFeatureExtractor, AutoModel, UniSpeechSatModel,
                          Wav2Vec2BertModel, Wav2Vec2FeatureExtractor,
                          Wav2Vec2Model, WavLMModel)

from utils import suppress_output
from encoders.rawnet2 import RawNet
from encoders.assist import W2V2Bert_AASIST, W2V2Bert_AASIST_HiddenStates
from copy import deepcopy

SAMPLING_RATE = 16_000
WINDOW_LENGTH = 512
HOP_LENGTH = 160
N_MFCC = 30


class Wav2Vec2Encoder(nn.Module):
    def __init__(self, freeze_feature_extractor: bool = True, device: str = "cuda"):
        super().__init__()
        self.device = device

        self.model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-xls-r-300m")
        self.model.to(device)
        self.preprocessor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-xls-r-300m")
        self.freeze_feature_extractor = freeze_feature_extractor
        if self.freeze_feature_extractor:
            for p in self.model.parameters():
                p.requires_grad_(False)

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


class WavLMEncoder(nn.Module):
    def __init__(self, freeze_feature_extractor: bool = True, device: str = "cuda"):
        super().__init__()
        self.device = device

        self.model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus")
        self.model.to(device)
        self.preprocessor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
        self.freeze_feature_extractor = freeze_feature_extractor
        if self.freeze_feature_extractor:
            for p in self.model.parameters():
                p.requires_grad_(False)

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


class UnispeevchSATEncoder(nn.Module):
    def __init__(self, freeze_feature_extractor: bool = True, device: str = "cuda"):
        super().__init__()
        self.device = device

        self.model = UniSpeechSatModel.from_pretrained("microsoft/unispeech-sat-base-plus")
        self.model.to(device)
        self.preprocessor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/unispeech-sat-base-plus")
        self.freeze_feature_extractor = freeze_feature_extractor
        if self.freeze_feature_extractor:
            for p in self.model.parameters():
                p.requires_grad_(False)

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


class Wav2Vec2_XLSR(nn.Module):
    def __init__(self, freeze_feature_extractor: bool = True, device: str = "cuda"):
        super().__init__()
        self.model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-large-xlsr-53")
        self.model.to(device)
        self.preprocessor = AutoFeatureExtractor.from_pretrained("facebook/wav2vec2-large-xlsr-53")
        self.freeze_feature_extractor = freeze_feature_extractor
        self.device = device

        if self.freeze_feature_extractor:
            for p in self.model.parameters():
                p.requires_grad_(False)

    def forward(self, x: Tensor, sample_rate: int = 16_000):
        x_pp = self.preprocessor(x.cpu().numpy(), sampling_rate=sample_rate, return_tensors="pt")
        x_pp = x_pp.to(self.device)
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



class MFCC(nn.Module):
    def __init__(
        self,
        sampling_rate: int = SAMPLING_RATE,
        win_length: int = WINDOW_LENGTH,
        hop_length: int = HOP_LENGTH,
        n_mfcc: int = N_MFCC,
        device: str = "cuda",
    ):
        super().__init__()
        self.n_mfcc = n_mfcc
        self.mfcc_fn = torchaudio.transforms.MFCC(
            sample_rate=sampling_rate,
            n_mfcc=n_mfcc,
            melkwargs={
                "n_fft": 512,
                "win_length": win_length,
                "hop_length": hop_length,
            },
        ).to(device)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim < 4:
            x = x.unsqueeze(1)  # (bs, 1, n_lfcc, frames)
        return self.mfcc_fn(x)

    @property
    def output_dim(self) -> int:
        return self.n_mfcc


class MFCCDoubleDelta(MFCC):
    def __init__(
        self,
        sampling_rate: int = SAMPLING_RATE,
        win_length: int = WINDOW_LENGTH,
        hop_length: int = HOP_LENGTH,
        n_mfcc: int = 30,
        device: str = "cuda",
    ):
        super().__init__(sampling_rate, win_length, hop_length, n_mfcc, device)
        self.delta_fn = torchaudio.transforms.ComputeDeltas(
            win_length=win_length,
            mode="replicate",
        )

    def forward(self, x: Tensor) -> Tensor:
        x = super().forward(x)
        delta = self.delta_fn(x)
        double_delta = self.delta_fn(delta)
        x = torch.cat((x, delta, double_delta), 2)  # -> [bs, 1, 30 * 3, 1500]
        return x

    @property
    def output_dim(self) -> int:
        return self.n_mfcc * 3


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
