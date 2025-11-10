### BAE-Net: A Low complexity and high fidelity Bandwidth-Adaptive neural network for speech super-resolution (https://arxiv.org/abs/2312.13722)

This workspace contains an implementation and supporting scripts for training and running a bandwidth-adaptive speech super-resolution model (a compact variant of the BAE-Net generator and a discriminator) inspired by the original repository. This repository also includes the support for the BAE-NET-lite version mentioned in the paper. The original upstream repository did not include some convenience scripts for dataset handling, training and inference; those were created locally and are documented below.

Original repository: https://github.com/yuguochencuc/BAE-Net
This workspace is a fork/local copy that adds convenience scripts (`data.py`, `train_bae_lite.py`, `infer.py`, `generator_bae_lite.py`, etc.) and small utilities to help run experiments; see the sections below for details about those additions.

## Files added / created locally

- `data.py` — a small dataset and collate implementation that loads paired high/low resolution audio files and pads batches for training. See "Data loader" section for details.
- `train_bae.py` - a training loop wired up to the generator, discriminator, STFT-based losses and TensorBoard logging. Saves checkpoints under `checkpoints/` by default
- `train_bae_lite.py` — a training loop wired up to the generator_bae_lite, discriminator, STFT-based losses and TensorBoard logging. Saves checkpoints under `checkpoints/` by default.
- `infer.py` — a simple inference script that loads a saved generator checkpoint and upsamples a low-resolution WAV to 48 kHz using the model's predicted magnitude and a flipped-phase heuristic.
- `test.ipynb` — quick notebook to instantiate and print model summaries for the generator and discriminator.

## Dependencies

Most dependencies are recorded in `requirements.txt`. Important packages used by the scripts include:

- Python 3.8+ (tested on macOS with zsh)
- torch, torchaudio
- soundfile (used by `data.py`) / pysoundfile
- tensorboard (for training logs)

Install with:

```bash
pip install -r requirements.txt
```

## Data loader (`data.py`)

Purpose: load paired high-resolution and low-resolution WAV files for training. The dataset expects two directories with the same basenames:

- `highres_dir`: directory containing original high-resolution WAVs (e.g. 48 kHz)
- `lowres_dir`: directory containing corresponding low-resolution WAVs (same basenames)

Key behavior and assumptions:

- The dataset lists all `.wav` files in `lowres_dir` and pairs them with files of the same basename in `highres_dir`.
- If sampling rates differ, both signals are resampled to 48 kHz before returning a pair.
- Returned tensors have shape `(1, T)` (mono) for both LR and HR signals.
- If the lengths differ after resampling, the shorter tensor is zero-padded on the right to match the longer one.
- `pad_collate` is provided for use with `DataLoader` to create uniform-length batches by padding within each batch.

Usage example (in `train_bae_lite.py`):

```python
from data import AudioPairDataset, pad_collate
from torch.utils.data import DataLoader

ds = AudioPairDataset(
	highres_dir="../data_synthesizer_BWE/speech",
	lowres_dir="../data_synthesizer_BWE/traindata",
	fs=48000
)
loader = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=pad_collate)
```

Notes: the dataset performs simple resampling using `torchaudio.transforms.Resample` if sample rates differ. For large datasets, consider pre-resampling to avoid runtime overhead.

## Training (`train_bae_lite.py`)

Purpose: standard training loop that alternates discriminator and generator updates, computes waveform and multi-resolution STFT losses, logs to TensorBoard, and saves checkpoints.

Highlights:

- Instantiates `Generator(input_size=769, dec_dim=64, norm='weight_norm')` and a `Discriminator(norm='spectral_norm')`.
- Uses a `WaveformLoss` and `MultiResolutionSTFTLoss` (from `stft_loss_48k.py`) alongside adversarial and feature-matching losses.
- Writes TensorBoard logs to `runs/bae_experiment_001` by default.
- Checkpoints saved to `checkpoints/checkpoint_epoch_{epoch}.pt` via `saveModelCheckPoint`.

Running training (example):

```bash
# from project root
python train_bae_lite.py
# or to run on CPU explicitly
python train_bae_lite.py --device cpu
```

Important command-line / config notes:

- The script uses `AudioPairDataset` and expects `highres_dir` and `lowres_dir` to be set near the bottom of the file (see the `if __name__ == "__main__"` block). Adjust paths and hyperparameters there as needed.
- Default optimizer settings are present in the script (Adam with small lr). Adjust `lr_g` and `lr_d` if training diverges.
- The training loop references STFT parameters (n_fft=1536, hop=768, win_length=1536). These values determine the shape of spectral inputs expected by the generator (magnitude spectrograms with frequency bins matching `input_size=769`).

Tips:

- If you run out of GPU memory, lower the batch size or reduce model sizes.
- Use TensorBoard to inspect losses and generated waveform artifacts: `tensorboard --logdir runs`.

## Inference (`infer.py`)

Purpose: load a saved generator checkpoint and upsample a provided low-resolution WAV file to a high-resolution WAV (default 48 kHz).

Workflow:

1. Load low-resolution WAV using `torchaudio.load`.
2. Compute STFT to obtain magnitude and phase.
3. Run the generator on the magnitude to predict the high-resolution magnitude.
4. Flip/expand the low-resolution phase into high-frequency bands using `flip_phase` helper (in `utils.py`) and reconstruct a complex spectrogram.
5. ISTFT back to time-domain and save with `torchaudio.save`.

Usage example:

```bash
python infer.py --input path/to/low_res.wav --output path/to/upconverted_48k.wav --ckpt checkpoints/checkpoint_epoch_10.pt --device cpu
```

Notes & assumptions:

- The generator expects the STFT/magnitude shapes used in training (n_fft/hop/win lengths above). Mismatch in STFT parameters between training and inference will result in incorrect shapes.
- `flip_phase` is a heuristic: it maps low-frequency phase onto higher bands (with some flipping logic) to create plausible high-frequency phase for reconstruction. This is not a learned phase model and may have artifacts.

## Quick troubleshooting

- "Shapes mismatch" errors: ensure `n_fft` and `input_size` match across training and inference.
- "Sampling rate mismatch" assertion in `data.py`: ensure the paired files exist for every basename in `lowres_dir` or adjust the dataset to list `highres_dir` instead.
- If the model output is silent or unstable, check that the generator checkpoint is correct and that the same STFT parameters are used for inference.

