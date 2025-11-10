import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
import math
import os
from data import AudioPairDataset, pad_collate
from generator_bae_lite import Generator
from discriminator_msstft_ygc import Discriminator
from stft_loss_48k import WaveformLoss, MultiResolutionSTFTLoss, feature_matching_loss, discriminator_loss, generator_loss
from utils import stft, flip_phase
import tqdm
from torch.utils.tensorboard import SummaryWriter


"""
Todo:
- add logging
- add the lower bound sampling rate for the flipped phase
"""

writer = SummaryWriter(log_dir="runs/bae_experiment_001")

def saveModelCheckPoint(epoch, path, generator, discriminator):
    os.makedirs(path, exist_ok=True)
    checkpoint = {
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
        'discriminator_state_dict': discriminator.state_dict(),
    }
    torch.save(checkpoint, os.path.join(path, f'checkpoint_epoch_{epoch}.pt'))

def train(
    generator, discriminator, dataloader,
    n_epochs=50, lr_g=2e-5, lr_d=1e-5,
    lambda_wav=100.0, lambda_stft=0.5, lambda_fm=10.0,
    checkpoint_path='checkpoints',
    device=torch.device("cuda")
):
    generator.to(device).train()
    discriminator.to(device).train()
    
    # load checkpoint if exists
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        generator.load_state_dict(checkpoint['generator_state_dict'])
        discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
    else:
        start_epoch = 1

    # Loss functions
    wav_loss_fn = WaveformLoss().to(device)
    stft_loss_fn = MultiResolutionSTFTLoss(
        fft_sizes=[1024, 2048, 512],
        hop_sizes=[120, 240, 50],
        win_lengths=[600, 1200, 240]
    ).to(device)

    # Optimizers
    opt_G = Adam(generator.parameters(), lr=lr_g, betas=(0.9, 0.999))
    opt_D = Adam(discriminator.parameters(), lr=lr_d, betas=(0.9, 0.999))

    # Training loop
    for epoch in range(start_epoch, n_epochs + 1):
        generator.train()
        discriminator.train()
        running_D, running_G = 0.0, 0.0

        # tqdm progress bar
        for i, (x_lr, x_hr) in tqdm.tqdm(enumerate(dataloader), total=len(dataloader)):
            x_lr = x_lr.to(device)
            x_hr = x_hr.to(device)
            window = torch.hann_window(1536, device=x_lr.device)
            # get the stft features 
            # 1) Remove the channel dim so stft sees [B, T]
            x_lr_noch = x_lr.squeeze(1)   # [B, T_lr]
            x_hr_noch = x_hr.squeeze(1)   # [B, T_hr]

            # 2) Run STFT
            x_lr_real, x_lr_imag = stft(x_lr_noch, fft_size=1536, hop_size=768, win_length=1536, window=window)
            x_hr_real, x_hr_imag = stft(x_hr_noch, fft_size=1536, hop_size=768, win_length=1536, window=window)

            # 3) Compute mag & phase
            x_lr_mag   = torch.sqrt(x_lr_real**2 + x_lr_imag**2)
            x_hr_mag   = torch.sqrt(x_hr_real**2 + x_hr_imag**2)
            x_lr_phase = torch.atan2(x_lr_imag, x_lr_real)
            x_hr_phase = torch.atan2(x_hr_imag, x_hr_real)

            # 4) Flip & move phase to device
            x_lr_phase_flipped = flip_phase(x_lr_phase, lr_fs=4000, fs=48000, n_fft=1536)
            x_lr_phase_flipped = x_lr_phase_flipped.to(device)

            # 5) Move mags to device, _then_ add the channel dimension back for Conv2D
            x_lr_mag, x_hr_mag = x_lr_mag.to(device), x_hr_mag.to(device)
            
            # print(f"x_lr_mag: {x_lr_mag.shape}, x_hr_mag: {x_hr_mag.shape}")

            # -- Discriminator Step --
            with torch.no_grad():
                x_sr_mag = generator(x_lr_mag)
                # build complex spectrogram
                complex_spec = torch.polar(x_sr_mag, x_lr_phase_flipped)
                # inverse STFT
                
                x_sr = torch.istft(
                    complex_spec,
                    n_fft=1536,
                    hop_length=768,
                    win_length=1536,
                    window=window,
                    length=x_lr.size(-1)
                ).unsqueeze(1)

            real_preds = discriminator(x_hr)
            fake_preds = discriminator(x_sr)

            loss_D = discriminator_loss(real_preds[-1][-1], fake_preds[-1][-1])

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            # -- Generator Step --
            x_sr_mag = generator(x_lr_mag)
            # reconstruct waveform
            complex_spec = torch.polar(x_sr_mag, x_lr_phase_flipped)
            
            x_sr = torch.istft(
                complex_spec,
                n_fft=1536,
                hop_length=768,
                win_length=1536,
                window=window,
                length=x_lr.size(-1)
            ).unsqueeze(1)

            loss_wav  = wav_loss_fn(x_sr, x_hr)
            loss_stft = stft_loss_fn(x_sr, x_hr)

            fake_preds_G = discriminator(x_sr)
            real_preds_G = discriminator(x_hr)

            loss_G_adv = generator_loss(real_preds_G[-1][-1], fake_preds_G[-1][-1])
            loss_fm = feature_matching_loss(real_preds_G, fake_preds_G)
            
            loss_G = lambda_wav * loss_wav + lambda_stft * loss_stft + loss_G_adv + lambda_fm * loss_fm

            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            running_D += loss_D.item()
            running_G += loss_G.item()
        avg_D = running_D / len(dataloader)
        avg_G = running_G / len(dataloader)
        writer.add_scalar("Loss/Discriminator", avg_D, epoch)
        writer.add_scalar("Loss/Generator",     avg_G, epoch)
        writer.add_scalar("Loss/Waveform",      loss_wav.item(), epoch)
        writer.add_scalar("Loss/STFT",          loss_stft.item(), epoch)
        writer.add_scalar("Loss/Adversarial", loss_G_adv.item(), epoch)
        writer.add_scalar("Loss/FeatureMatching", loss_fm.item(), epoch)
        
        print(
            f"Epoch {epoch}/{n_epochs} | "
            f"D_loss: {running_D/len(dataloader):.4f} | "
            f"G_loss: {running_G/len(dataloader):.4f} | "
            f"wav: {loss_wav.item():.4f} | "
            f"stft: {loss_stft.item():.4f} | "
            f"adv: {loss_G_adv.item():.4f}"
        )
    writer.close()
if __name__ == "__main__":
    # Dummy data loader; replace with your dataset
    ds = AudioPairDataset(
        highres_dir="../data_synthesizer_BWE/speech",
        lowres_dir="../data_synthesizer_BWE/traindata",
        fs=48000
    )
    loader = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=pad_collate)

    # Instantiate models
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
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )