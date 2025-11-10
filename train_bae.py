import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
import os
from data import AudioPairDataset, pad_collate
from generator_bwe_icassp_phasen_new_inter import Generator
from discriminator_msstft_ygc import Discriminator
from stft_loss_48k import (
    WaveformLoss, MultiResolutionSTFTLoss,
    feature_matching_loss, discriminator_loss, generator_loss
)
from utils import stft, flip_phase
import tqdm

"""
Todo:
- add logging
- add the lower bound sampling rate for the flipped phase
"""

def save_model_checkpoint(epoch, path, generator, discriminator):
    os.makedirs(path, exist_ok=True)
    fn = os.path.join(path, f'checkpoint_epoch_{epoch}.pt')
    torch.save({
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
    }, fn)

def load_latest_checkpoint(path, generator, discriminator):
    if not os.path.isdir(path):
        return 1
    cks = [f for f in os.listdir(path) if f.startswith('checkpoint_epoch_') and f.endswith('.pt')]
    if not cks:
        return 1
    # pick the highest epoch
    latest = max(cks, key=lambda f: int(f.split('_')[-1].split('.')[0]))
    data = torch.load(os.path.join(path, latest))
    generator.load_state_dict(data['generator_state_dict'])
    discriminator.load_state_dict(data['discriminator_state_dict'])
    return data['epoch'] + 1

def train(
    generator, discriminator, dataloader,
    n_epochs=50, lr_g=2e-5, lr_d=1e-5,
    lambda_wav=100.0, lambda_stft=0.5, lambda_fm=10.0,
    checkpoint_path='checkpoints',
    device=torch.device("cuda")
):
    generator.to(device).train()
    discriminator.to(device).train()

    start_epoch = load_latest_checkpoint(checkpoint_path, generator, discriminator)

    # Loss fns
    wav_loss_fn  = WaveformLoss().to(device)
    stft_loss_fn = MultiResolutionSTFTLoss(
        fft_sizes=[1024, 2048, 512],
        hop_sizes=[120, 240, 50],
        win_lengths=[600, 1200, 240]
    ).to(device)

    opt_G = Adam(generator.parameters(), lr=lr_g, betas=(0.9, 0.999))
    opt_D = Adam(discriminator.parameters(), lr=lr_d, betas=(0.9, 0.999))

    for epoch in range(start_epoch, n_epochs + 1):
        running_D, running_G = 0.0, 0.0

        for x_lr_wav, x_hr_wav in tqdm.tqdm(dataloader, total=len(dataloader)):
            x_lr_wav = x_lr_wav.to(device)          # [B,1,T_lr]
            x_hr_wav = x_hr_wav.to(device)          # [B,1,T_hr]
            window   = torch.hann_window(1536, device=device)

            # remove channel dim
            x_lr_noch = x_lr_wav.squeeze(1)         # [B, T_lr]
            x_hr_noch = x_hr_wav.squeeze(1)         # [B, T_hr]

            # 1) STFT on low-res and high-res
            lr_r, lr_i = stft(x_lr_noch, fft_size=1536, hop_size=768, win_length=1536, window=window)
            hr_r, hr_i = stft(x_hr_noch, fft_size=1536, hop_size=768, win_length=1536, window=window)

            # 2) Flip the phase on low-res, rebuild real/imag at high rate
            lr_mag   = torch.sqrt(lr_r**2 + lr_i**2)
            lr_phase = torch.atan2(lr_i, lr_r)
            lr_phase_flip = flip_phase(lr_phase, lr_fs=8000, fs=48000, n_fft=1536).to(device)

            # reconstruct complex LR at 48 kHz spec, then split to real/imag
            complex_lr = torch.polar(lr_mag.to(device), lr_phase_flip)      # complex tensor [B, F, T]
            real_lr, imag_lr = complex_lr.real, complex_lr.imag              # [B, F, T] each

            # 3) pack as 2-channel input: real & imag
            spec_lr = torch.stack([real_lr, imag_lr], dim=1)                 # [B, 2, F, T]

            # … then discriminator step with no_grad:

            with torch.no_grad():
                pred_spec = generator(spec_lr)          # [B, 2, F, T], real & imag
                real_sr = pred_spec[:, 0]
                imag_sr = pred_spec[:, 1]
                complex_sr = torch.complex(real_sr, imag_sr)
                x_sr_d = torch.istft(
                    complex_sr, n_fft=1536, hop_length=768, win_length=1536,
                    window=window, length=x_hr_noch.size(-1)
                ).unsqueeze(1)

            # … and generator step similarly:

            pred_spec = generator(spec_lr)
            real_sr = pred_spec[:, 0]
            imag_sr = pred_spec[:, 1]
            complex_sr = torch.complex(real_sr, imag_sr)
            x_sr_g = torch.istft(
                complex_sr, n_fft=1536, hop_length=768, win_length=1536,
                window=window, length=x_hr_noch.size(-1)
            ).unsqueeze(1)
            
            real_preds = discriminator(x_hr_wav)
            fake_preds = discriminator(x_sr_d)
            loss_D = discriminator_loss(real_preds[-1][-1], fake_preds[-1][-1])

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            #
            # Generator step
            #
            pred_spec = generator(spec_lr)
            mag_pred  = pred_spec[:, 0]
            phase_pred= pred_spec[:, 1]
            complex_pred = torch.polar(mag_pred, phase_pred)

            x_sr_g = torch.istft(
                complex_pred,
                n_fft=1536,
                hop_length=768,
                win_length=1536,
                window=window,
                length=x_hr_noch.size(-1)
            ).unsqueeze(1)

            loss_wav  = wav_loss_fn(x_sr_g, x_hr_wav)
            loss_stft = stft_loss_fn(x_sr_g, x_hr_wav)

            fake_preds_G = discriminator(x_sr_g)
            real_preds_G = discriminator(x_hr_wav)

            loss_G_adv = generator_loss(real_preds_G[-1][-1], fake_preds_G[-1][-1])
            loss_fm    = feature_matching_loss(real_preds_G, fake_preds_G)

            loss_G = (lambda_wav * loss_wav
                      + lambda_stft * loss_stft
                      + loss_G_adv
                      + lambda_fm * loss_fm)

            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            running_D += loss_D.item()
            running_G += loss_G.item()

        print(
            f"Epoch {epoch}/{n_epochs} | "
            f"D_loss: {running_D/len(dataloader):.4f} | "
            f"G_loss: {running_G/len(dataloader):.4f} | "
            f"wav: {loss_wav.item():.4f} | "
            f"stft: {loss_stft.item():.4f} | "
            f"adv: {loss_G_adv.item():.4f}"
        )

        # log the losses
        
        save_model_checkpoint(epoch, checkpoint_path, generator, discriminator)


if __name__ == "__main__":
    ds     = AudioPairDataset(
        highres_dir="../data_synthesizer_BWE/speech",
        lowres_dir="../data_synthesizer_BWE/traindata",
        fs=48000
    )
    loader = DataLoader(
        ds, batch_size=8, shuffle=True, collate_fn=pad_collate
    )

    gen  = Generator(input_size=769, dec_dim=64, norm='weight_norm')
    disc = Discriminator(norm='spectral_norm')

    train(
        generator=gen,
        discriminator=disc,
        dataloader=loader,
        n_epochs=50,
        lr_g=2e-5,
        lr_d=1e-5,
        lambda_wav=100.0,
        lambda_stft=0.5,
        lambda_fm=10.0,
        checkpoint_path='checkpoints',
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )