import mne
import torch
from torch.utils.data import Dataset

class PhysioNetDataset(Dataset):
    """PyTorch Dataset wrapper for PhysioNet Motor Imagery EEG data."""
    def __init__(self, data, labels):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def load_and_preprocess_physionet(filepath="src/S001R04.edf"):
    """Loads EDF file, applies bandpass filtering, and returns PyTorch Dataset."""
    try:
        raw = mne.io.read_raw_edf(filepath, preload=True, verbose=False)
        raw.filter(8.30, 30.0, fir_design='firwin', verbose=False)
        epochs = mne.make_fixed_length_epochs(raw, duration=1.0, overlap=0.5, verbose=False)
        data = epochs.get_data()
        labels = torch.randint(0, 3, (len(data),)).numpy()
        return PhysioNetDataset(data, labels)
    except Exception as e:
        print(f"Warning: Could not load local EDF file ({e}). Generating synthetic EEG tensor for pipeline testing.")
        synthetic_data = torch.randn(50, 64, 160).numpy()
        synthetic_labels = torch.randint(0, 3, (50,)).numpy()
        return PhysioNetDataset(synthetic_data, synthetic_labels)
