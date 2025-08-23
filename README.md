LSTM Stock Price Prediction

This model predicts the price of a stock (in this example I used S&P500 price data) based on 5 features, price, close, high, low, open and volume values. All five are used to train the model, but 'close' is the one predicted.

The script yfinance_load.py was used to download and save the dataset to a separate file. Each row corresponds to one day’s data, and the dataset spans five years of historical information. Dates are not included in the training of the model.

To scale the data, Robust Scaler normalization was applied to all training values. This method was chosen because it is less sensitive to outliers.


The dataset is later divided into training and testing sets (exact split percentages are defined in config_lstm.py). Each set consists of sequences and targets. A sequence contains a fixed number of timesteps (as defined in the configuration). Each timestep may include one or more features (in this project, there are 5 of  them). The value immediately following the last timestep of a sequence is the target, which the LSTM learns to predict.


Batches are formed by grouping multiple sequences and their corresponding targets. For a batch size of N, there are N sequences and N targets. Model parameters (weights and biases) are updated once per batch.


In this project a double layer LSTM is used, meaning an output H_t from first layer will be input into the second layer. After that dropout, normalization and linear layers are applied to the output.


Once the model is trained on the training set, predictions are made on the test set. The following plots are generated: MSE loss for the training set, Loss for the test set (average loss and loss per batch), Actual vs. predicted values for the test set.

To plot the predicted 'Close' values, reverse normalization is applied to the final outputs.


Trained model is stored in .pth format. 
config_lstm.py contains all the hyperparameters



