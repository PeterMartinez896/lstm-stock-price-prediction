import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import RobustScaler

def load(path):
    file = pd.read_csv(path, skiprows=3)
    file.columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
    data = file[['Open', 'High', 'Low', 'Close', 'Volume']].values
    #normalazing data with robust scaler 
    scaling = RobustScaler()
    norm_data = scaling.fit_transform(data)

    #since normalization was applied, for the predicted value ('close'), to get predictions we apply reverse normalization. for robust scaling:  (normalized_val*iqr)+median
    close_params = {
        'median': scaling.center_[3],
        'iqr': scaling.scale_[3]
    }
    return norm_data, close_params['median'], close_params['iqr']
 
def create_seq(data, seq_len):  #data is supposed to be normalized data, seq_len is imported from config_lstm
    sequences, targets = [], []
    for i in range(len(data) - seq_len):
        sequences.append(data[i:i+seq_len])
        targets.append(data[i+seq_len, 3])
    return np.array(sequences), np.array(targets)


def train_test_split(sequences, targets, test_size=0.2):
    split_idx = int(len(sequences) * (1 - test_size))
    return (
        sequences[:split_idx], 
        targets[:split_idx],
        sequences[split_idx:], 
        targets[split_idx:]
    ) #separetely sequences and targets

class dataset(Dataset):
    def __init__(self, sequences, targets):
        self.X = torch.tensor(sequences, dtype=torch.float32)
        self.y = torch.tensor(targets, dtype=torch.float32)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]



def get_data_loaders(filepath, seq_length=60, batch_size=32, test_size=0.2):
    data, close_median, close_iqr = load(filepath) #loading the data
    
    sequences, targets = create_seq(data, seq_length) #creating sequences and targets
    
    X_train, y_train, X_test, y_test = train_test_split(sequences, targets, test_size)#splitting
    
    train_loader = DataLoader(
        dataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True
    ) 
    test_loader = DataLoader(
        dataset(X_test, y_test),
        batch_size=batch_size,
        shuffle=False
    )#datasets and loads
    
    return train_loader, test_loader, close_median, close_iqr
