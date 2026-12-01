# Right Tool for the Right Task: Detecting Emotive Deepfakes using Emotive Features

This repository contains research code for training and evaluating a deepfake detector that combines emotion and deepfake detection features. The baseline configuration uses a wav2vec emotion encoder, a Wav2Vec2-BERT/AASIST deepfake encoder and concatenation fusion.

## Environment

The code uses Python 3.10 or later syntax. Install the dependencies listed in `requirements.txt` in a suitable Python environment:

```bash
pip install -r requirements.txt
```

Dependency versions and compatibility have not been verified for this release. Some encoders load pretrained models through Hugging Face or ModelScope and may require network access on first use.

Training and evaluation through the entry points require a CUDA-capable GPU and a compatible PyTorch installation. The experiments described in the paper used one NVIDIA H100 GPU per run.

## Configuration and data

Copy `configs/baseline.yaml` to a local configuration file and replace the author-specific paths. In particular, set `emofake_dir`, `emospooftts_dir`, `esd_dir` and `checkpoint.path` as needed. The RawNet2 and wav2vec-BERT AASIST options also require the corresponding files in `pretrained_checkpoints`; their sources and the checkpoints used for the paper need to be documented. Environment variables are expanded in `checkpoint.path`; use literal paths for dataset and pretrained checkpoint paths.

For the default EmoFake dataset, the loader expects the following structure for each language and split:

```text
emofake_dir/
  English/                 # also Chinese/
    train/                 # also dev/ and test/
      label.txt
      wav/
        <audio files>
```

Each line of `label.txt` contains a filename and a label separated by whitespace. Labels and source identifiers must match the mappings in the configuration. `language.train` selects the languages used for training and development. The main script evaluates EmoFake on English, Chinese and both combined; it does not use `language.test` to select those evaluations.

For EmoSpoofTTS, the loader expects `wav_list/wav_list/*.txt` under `emospooftts_dir`, synthesized audio under `<model>/<model>/<speaker>/<emotion>/`, and matching ESD audio under `<esd_dir>/<speaker>/<emotion>/`. The configured model mapping and the seeded speaker split determine the subsets. Dataset acquisition instructions and the exact preparation used for the paper still need to be documented.

The ASV19, InTheWild and ASV5 dataset roots are currently hardcoded in `dataloaders/__init__.py`. The InTheWild and ASV5 branches construct train, development and test datasets with identical arguments; do not use those branches to report independent train/test results without establishing appropriate splits. The `emodatasets` branch also needs review before use: its EmoSpoofTTS constructor calls omit required speaker arguments.

## Training and evaluation

From the repository root, after preparing the environment, data and configuration, the main entry point is:

```bash
python main.py --config path/to/config.yaml
```

Without `--config`, it reads `configs/baseline.yaml`. The script trains, validates after each epoch, saves checkpoints under the configured checkpoint directory and a locally generated run ID, and then evaluates the final checkpoint, the checkpoint named `model_best.pth`, and an ensemble of the last three checkpoints. EmoFake evaluation reports English, Chinese and combined results.


`main_resume.py` is a separate resume script, but it currently loads a hardcoded checkpoint path and requires review and local modification before use. The scripts and instructions above have been inspected statically; they have not been run or verified in the current environment.
