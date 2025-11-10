import os
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import soundfile as sf
import torch

def pad_collate(batch):
    x_lrs, x_hrs = zip(*batch)  # two lists of [1×T] tensors
    # find the max length in each modality
    max_lr = max(x.shape[-1] for x in x_lrs)
    max_hr = max(x.shape[-1] for x in x_hrs)

    # pad to (1, max_len) on the right
    x_lrs = [F.pad(x, (0, max_lr - x.shape[-1])) for x in x_lrs]
    x_hrs = [F.pad(x, (0, max_hr - x.shape[-1])) for x in x_hrs]

    return torch.stack(x_lrs, dim=0), torch.stack(x_hrs, dim=0)

class AudioPairDataset(Dataset):
    def __init__(self, highres_dir, lowres_dir, fs=48000):
        """
        highres_dir: path to original high-res .wav files
        lowres_dir:  path to generated low-res .wav files
        Assumes same basenames in both dirs.
        """
        self.highres_dir = highres_dir
        self.lowres_dir  = lowres_dir

        # list all low-res .wav basenames
        self.basenames = [
            os.path.splitext(f)[0]
            for f in os.listdir(lowres_dir)
            if f.lower().endswith('.wav')
        ]
        self.basenames.sort()

    def __len__(self):
        return len(self.basenames)

    def __getitem__(self, idx):
        base = self.basenames[idx]
        high_path = os.path.join(self.highres_dir, f"{base}.wav")
        low_path  = os.path.join(self.lowres_dir,  f"{base}.wav")

        # load
        x_hr, sr_hr = sf.read(high_path)   # numpy array, shape (N,)
        x_lr, sr_lr = sf.read(low_path)

        # (optional) assert sr_hr == sr_lr, else resample here
        assert sr_hr == sr_lr, "Sampling rates differ!"
        
        if sr_hr != 48000:
            # resample to 48kHz
            import torchaudio
            resampler = torchaudio.transforms.Resample(orig_freq=sr_hr, new_freq=48000)
            hr_tensor = torch.from_numpy(x_hr).to(resampler.kernel.dtype)
            resampled = resampler(hr_tensor)
            x_hr = resampled.to(torch.float32).numpy()
            
        if sr_lr != 48000:
            # resample to 48kHz
            import torchaudio
            resampler = torchaudio.transforms.Resample(orig_freq=sr_lr, new_freq=48000)
            lr_tensor = torch.from_numpy(x_lr).to(resampler.kernel.dtype)
            resampled = resampler(lr_tensor)
            x_lr = resampled.to(torch.float32).numpy()
            
            

        # to torch.Tensor with shape (1, T)
        x_hr = torch.from_numpy(x_hr).float().unsqueeze(0)
        x_lr = torch.from_numpy(x_lr).float().unsqueeze(0)
        
        # check if the lengths are equal
        if x_hr.shape[1] != x_lr.shape[1]:
            # pad the shorter one with zeros
            if x_hr.shape[1] < x_lr.shape[1]:
                padding = torch.zeros(1, x_lr.shape[1] - x_hr.shape[1])
                x_hr = torch.cat((x_hr, padding), dim=1)
            else:
                padding = torch.zeros(1, x_hr.shape[1] - x_lr.shape[1])
                x_lr = torch.cat((x_lr, padding), dim=1)
                

        return x_lr, x_hr

# --- usage example ---
if __name__ == "__main__":
    HIGH_DIR = "../data_synthesizer_BWE/speech"     # your original high-res files
    LOW_DIR  = "../data_synthesizer_BWE/traindata"  # your low-res outputs

    dataset = AudioPairDataset(HIGH_DIR, LOW_DIR, fs= 48000)
    loader  = DataLoader(dataset,
                         batch_size=8,
                         shuffle=True,
                         pad_collate=pad_collate,
                         num_workers=4,
                         drop_last=True)

    print(f"Dataset size: {len(dataset)}")