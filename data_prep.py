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

'''
class Data_prep(Dataset):
    def __init__(self, data_d, seq_len, target, train=True): #where data_d is a the data (in a form of dictionary)
        self.data = data_d
        self.seq_len = seq_len
        self.target = target
        self.train = train

        self.feats = self.prep_feats()
        self.targets = self.prep_targets()
    
    def prep_feats(self):
        #initial: {'date': ..., 'open': ..., ....}  --> day 1 [feat1,..., feat5], day 2 [feat1,...,feat5]
        numerical_features = ['open', 'high', 'low', 'close', 'volume']  
        features = np.stack([self.data[k] for k in numerical_features], axis=-1)
                            
        #creating sequences                    
        sequences = []  #sequences are going to be direct inputs into the lstm
        for i in range(len(features) - self.seq_len):
            seq = features[i:i+self.seq_len]
            sequences.append(seq)

        return np.array(sequences, dtype=np.float32)
    
    def prep_targets(self):
        targets = self.data[self.target][self.seq_len:]     
        return targets.astype(np.float32)
        
        
    def __len__(self):
        return len(self.feats)
    
    def __getitem__(self, idx):
        features = torch.from_numpy(self.feats[idx])
        target = torch.tensor(self.targets[idx])
        return features, target
        
def get_data(data_d, batch_size, test_size, seq_len, target):
    total_samples = len(data_d['close']) - seq_len
    split_idx = int(total_samples * (1 - test_size))
    
    train_data = {k: v[:split_idx+seq_len] for k, v in data_d.items()}
    train_dataset = Data_prep(
        train_data, 
        seq_len,
        target,
        train=True
    )


    test_data = {k: v[split_idx:] for k, v in data_d.items()}
    test_dataset = Data_prep(
        test_data,
        seq_len,
        target,
        train=False
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True   #shuffle for training
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False  
    )
    
    return train_loader, test_loader
'''