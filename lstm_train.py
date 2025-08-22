#in train_model() i would like to define a list called loss
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm 
import matplotlib.pyplot as plt

from config_lstm import Configuration
from model import LSTM
from data_prep import get_data_loaders

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = LSTM(Configuration.INPUT_SIZE,
                 Configuration.HIDDEN_SIZE,
                 Configuration.NUM_LAYERS,
                 Configuration.DROPOUT,
                 output_steps=1)

def train_model(model, train_loader, criterion, optimizer, epochs, device):
    model.train() #set training mode

    val_train_list = []

    for epoch in range(epochs):
        running_loss = 0.0
        
        loop = tqdm(train_loader, leave=True)
        for batch_X, batch_y in loop:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            # forward pass
            outputs = model(batch_X).squeeze()  
            loss = criterion(outputs, batch_y)
            
            # backpropagation
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # updating stats
            running_loss += loss.item()
            
            # updating progress bar
            loop.set_description(f"Epoch [{epoch+1}/{epochs}]")
            loop.set_postfix(loss=loss.item())
        
        epoch_loss = running_loss / len(train_loader)
        val_train_list.append(epoch_loss)
        print(f'Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.4f}')


    return val_train_list


def eval_model(model, test_loader, criterion, device):
    model.eval()
    total_loss = 0.0 #question 
    
    eval_vals_list = []

    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X).squeeze()
            loss = criterion(outputs, batch_y)
            total_loss += loss.item()
            eval_vals_list.append(loss.item())
    
    avg_loss = total_loss / len(test_loader)
    print(f'Test Loss: {avg_loss:.4f}')
    return avg_loss, eval_vals_list


def main_func():
    train_loader, test_loader, close_median, close_iqr = get_data_loaders(
        filepath=r'C:\Users\petsa\OneDrive\Python learning\LSTM\sp_data.csv',
        seq_length=Configuration.SEQUENCE_LENGTH,
        batch_size=Configuration.BATCH_SIZE,
        test_size=Configuration.TEST_SIZE
    ) #data loaders with robust scaling applied

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=Configuration.LEARNING_RATE, 
        weight_decay=0.01
    )

    train_losses = train_model(
        model,
        train_loader,
        criterion,
        optimizer,
        Configuration.NUM_EPOCHS,
        device
    )

    test_loss, test_losses = eval_model(
        model,
        test_loader,
        criterion,
        device
    ) #evaluating (testing the model with ajusted parameters)

    torch.save({
        'model_state_dict': model.state_dict(),
        'close_median': close_median,
        'close_iqr': close_iqr
    }, 'stock_lstm.pth') #saving



    plt.figure(figsize=(15, 10))
    plt.subplot(2, 2, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training Loss')
    plt.grid(True)

    plt.subplot(2, 2, 2)
    plt.plot(test_losses, label='Test Loss', color='orange')
    plt.axhline(y=test_loss, color='red', linestyle='--', 
                label=f'Avg Test Loss: {test_loss:.4f}')
    plt.xlabel('Batch')
    plt.ylabel('MSE Loss')
    plt.title('Test Loss')
    plt.legend()
    plt.grid(True)


    plt.subplot(2, 1, 2)


    model.eval()
    all_preds = []
    all_actual = []
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X).squeeze()
            all_preds.extend(outputs.cpu().numpy())
            all_actual.extend(batch_y.cpu().numpy())

    
    all_preds = np.array(all_preds)
    all_actual = np.array(all_actual)


    if 'close_median' in locals():
        all_preds = (all_preds * close_iqr) + close_median
        all_actual = (all_actual * close_iqr) + close_median

    
    plt.plot(all_actual, label='Actual Values', alpha=0.7)
    plt.plot(all_preds, '--', label='Predictions', color='red', alpha=0.7)
    plt.xlabel('Test Samples')
    plt.ylabel('Close Price')
    plt.title('Model Predictions vs Actual Values (Test Set)')
    plt.legend()
    plt.grid(True)


    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main_func()



'''


    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    data_dict = stock_data 

    train_data, test_data = get_data(data_dict, 
                                     Configuration.BATCH_SIZE, 
                                     Configuration.TEST_SIZE,
                                     Configuration.SEQUENCE_LENGTH,
                                     Configuration.TARGET_COL)

    
    
    loss_f = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=Configuration.LEARNING_RATE, weight_decay=0.01)

    batches_train = train_model(model,
                train_data,
                loss_f,
                optimizer,
                Configuration.NUM_EPOCHS,
                device)
    
    test_loss, batches_test = eval_model(model, test_data, loss_f, device)
    
    torch.save(model.state_dict(), 'stock_lstm.pth')

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(batches_train, label='Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss per Epoch')
    plt.grid(True)


    plt.subplot(1, 2, 2)
    plt.plot(batches_test, label='Test Batch Losses', color='orange')
    plt.axhline(y=test_loss, color='red', linestyle='--', 
                label=f'Avg Test Loss: {test_loss:.4f}')
    plt.xlabel('Batch Number')
    plt.ylabel('Loss')
    plt.title('Test Loss per Batch')
    plt.legend()
    plt.grid(True)


    plt.tight_layout()
    plt.show()




main_func(model)


'''