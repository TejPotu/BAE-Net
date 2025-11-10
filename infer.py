import torch
import torchaudio
from generator_bae_lite import Generator
from utils import flip_phase, stft, istft

def load_generator(checkpoint_path, device):
    # instantiate model & load weights
    model = Generator(input_size=769, dec_dim=64, norm='weight_norm')
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(ckpt['generator_state_dict'])
    model.eval(inference=True)
    return model.to(device)

def infer(
    input_path: str,
    output_path: str,
    checkpoint_path: str,
    device: str = 'cuda',
    hr_sr: int = 48000,
    n_fft: int = 1536,
    hop_length: int = 768,
    win_length: int = 1536,
):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    gen = load_generator(checkpoint_path, device)

    # 1) load and (if needed) down-mix to mono
    wav, sr = torchaudio.load(input_path)                   # [1, T]
    wav = wav.to(device)

    # 2) STFT
    window = torch.hann_window(win_length, device=device)
    wav_noch = wav  # already [1, T]
    real, imag = torch.stft(
        wav_noch,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        return_complex=False,
    )  # gives (2, 1, F, T) or tuple
    # if returned tuple: real, imag = real_imag_tensor.unbind(-1)

    # 3) magnitude & phase
    mag = torch.sqrt(real**2 + imag**2).squeeze(0)          # [F, T]
    phase = torch.atan2(imag, real).squeeze(0)              # [F, T]

    # 4) run generator (add batch+channel dims)
    mag_in = mag.unsqueeze(0).to(device)       # [1,1,F,T]
    with torch.no_grad():
        mag_sr = gen(mag_in).squeeze(0)          # [F, T]

    # 5) flip low-res phase into high bands
    phase_flipped = flip_phase(
        phase.unsqueeze(0), lr_fs=8000, fs=hr_sr, n_fft=n_fft
    ).squeeze(0)                                            # [F, T]

    # 6) reconstruct complex STFT
    real_sr = mag_sr * torch.cos(phase_flipped)
    imag_sr = mag_sr * torch.sin(phase_flipped)

    # 7) ISTFT back to time-domain
    waveform_sr = torch.istft(
        torch.stack([real_sr, imag_sr], dim=-1),
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        length=int(wav.shape[-1]),
    )

    # 8) save
    torchaudio.save(output_path, waveform_sr.cpu().unsqueeze(0), hr_sr)
    print(f"Upsampled audio saved to {output_path}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--input",  required=True, help="path to low-res wav (e.g. 8 kHz)")
    p.add_argument("--output", required=True, help="where to write 48 kHz wav")
    p.add_argument("--ckpt",   required=True, help="your .pt checkpoint")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    infer(
        args.input,
        args.output,
        args.ckpt,
        device=args.device,
    )