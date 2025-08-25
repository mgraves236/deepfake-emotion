import torch
from model import EmoDeepfakeDetector
from train import train_model
from config import emo_model_name, df_model_name, dropout_v
from huggingface_hub import hf_hub_download
from speechbrain.inference.speaker import EncoderClassifier
from transformers import AutoConfig, Wav2Vec2FeatureExtractor, AutoModel
from modelscope.models import Model
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EmoDeepfakeDetector(emo_model_name, df_model_name, dropout_v).to(device)

# Load encoders
if emo_model_name == "wav2vec":
    emo_encoder = AutoModel.from_pretrained("harshit345/xlsr-wav2vec-speech-emotion-recognition")
    emo_processor = Wav2Vec2FeatureExtractor.from_pretrained("harshit345/xlsr-wav2vec-speech-emotion-recognition")
    emo_encoder.eval()
    emo_encoder.to('cuda')
if emo_model_name == "emotion2vec":
    emo_encoder = pipeline(task=Tasks.emotion_recognition, model="iic/emotion2vec_base", device="cuda")
    emo_processor = None

df_encoder = None

train_model(model, device, emo_model_name, df_model_name, emo_encoder, df_encoder, emo_processor)
