import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import json
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression

from src.load_data import load_and_clean_data
from src.modeling.neural_net import ResidualNN # Updated import

def train(model, dataloader, epochs=50, lr=0.001):
    """Training loop for the residual NN."""
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    losses = []

    print("Starting NN training on linear model residuals...")
    for epoch in range(epochs):
        epoch_loss = 0.0
        for features, targets in dataloader:
            optimizer.zero_grad()

            nn_pred = model(features)
            loss = criterion(nn_pred, targets)

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_epoch_loss = epoch_loss / len(dataloader)
        losses.append(avg_epoch_loss)
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], MSE Loss: {avg_epoch_loss:.4f}')

    return losses

def main():
    print("Loading data...")
    df = load_and_clean_data('data/building_data.csv')

    df['T_in_lagged'] = df['T_in'].shift(1)
    df.dropna(inplace=True)

    features_cols = ['T_in_lagged', 'T_out', 'P_heat', 'Q_solar']
    target_col = 'T_in'

    X = df[features_cols]
    y = df[target_col]

    print("Fitting linear model to get residuals...")
    linear_model = LinearRegression().fit(X, y)
    linear_preds = linear_model.predict(X)
    df['residual'] = y - linear_preds

    train_size = int(0.7 * len(df))
    df_train = df.iloc[:train_size]

    X_train = torch.tensor(df_train[features_cols].values, dtype=torch.float32)
    y_train = torch.tensor(df_train['residual'].values, dtype=torch.float32).view(-1, 1)

    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)

    nn_model = ResidualNN(input_size=len(features_cols))
    training_losses = train(nn_model, train_loader, epochs=50, lr=0.001)

    torch.save(nn_model.state_dict(), 'src/modeling/residual_nn.pth')
    print("Residual NN model saved to src/modeling/residual_nn.pth")

    plt.figure(figsize=(10, 5))
    plt.plot(training_losses, label='MSE Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Residual NN Training Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('residual_nn_training_loss.png')
    print("Training loss plot saved to residual_nn_training_loss.png")

if __name__ == '__main__':
    main()
