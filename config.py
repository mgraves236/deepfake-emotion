emofake_dir = './deepfake-emotion/datasets/emofake'
emospooftts_dir = './deepfake-emotion/datasets/EmoSpoof-TTS'
esd_dir = './deepfake-emotion/datasets/esd/Emotion Speech Dataset'

# Choose upstream model (frontend) for emotion embeddings
emo_model_array = ["emotion2vec", "wav2vec"]
emo_model_name = emo_model_array[0]

# Choose upstream model (frontend) for speaker verification embeddings
df_model_array = ["wav2vec", "wavlm", "lfcc", "unispeech-sat"]
df_model_name = df_model_array[0]

# Choose dataset to evaluate
dataset_array = ["emofake", "emospooftts"]
dataset_name = dataset_array[0]

# Audio files config
target_sr = 16000
target_len_s = 4

# Training hyperparameters
batch_size = 8
num_epochs = 50
learning_rate = 1e-4
save_interval = 5
dropout_v = 0.4
aug_prob = 0.5
rawboost_algo = "rawboost_4"

seeds = [93829758, 93847482, 69620752, 85127261, 51385573]
rd_seed = seeds[0]

# Checkpoint config
save_interval = 10
checkpoint_path = "./deepfake-emotion/checkpoints"

# Dataset mapping
label_mapping = {"spoof": 0, "bonafide": 1}
esd_gendermap = {'0006': 'm', '0004': 'm', '0005': 'm', '0010': 'm', '0008': 'm', '0011': 'm', '0013': 'm', '0012': 'm', '0020': 'm', '0014': 'm',
                     '0001': 'f', '0003': 'f', '0002': 'f', '0009': 'f', '0007': 'f', '0016': 'f', '0017': 'f', '0015': 'f', '0019': 'f', '0018': 'f'}
emofake_sources = {'S1': 'VAW-GAN-CWT', 'S2': 'DeepEST', 'S3':'Seq2Seq-EVC', 'S4': 'CycleGAN-EVC', 'S5': 'CycleTransGAN', 'S6': 'EmoCycleGAN', 'S7': 'StarGAN-EVC'}
emospooftts_sources = {'t1': 'StyleTTS2', 't2':'F5TTS', 't3':'CosyVoice'}
emospooftts_split = {'test': 'StyleTTS2', 'dev': 'F5TTS', 'train': 'CosyVoice'}


# RawBoost config
# LnL_convolutive_noise parameters
nBands = 5
minF = 20
maxF = 8000
minBW = 100
maxBW = 1000
minCoeff = 10
maxCoeff = 100
minG = 0
maxG = 0
minBiasLinNonLin = 5
maxBiasLinNonLin = 20
N_f = 5
# ISD_additive_noise parameters
P = 10
g_sd = 2
# SSI_additive_noise parameters
SNRmin = 10
SNRmax = 40



