import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import json
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from src.load_data import load_and_clean_data
from src.modeling.hybrid_model import ResidualNN

class LinearHybridModel:
    def __init__(self, linear_model, nn_model):
        self.linear_model = linear_model
        self.nn_model = nn_model

    def predict(self, X):
        linear_pred = self.linear_model.predict(X)
        nn_input = torch.tensor(X.values, dtype=torch.float32)
        with torch.no_grad():
            nn_residual = self.nn_model(nn_input).numpy().flatten()
        return linear_pred + nn_residual

def main():
    print("Loading data and models...")
    df = load_and_clean_data('data/building_data.csv')
    nn_model_path = 'src/modeling/residual_nn.pth'

    # Prepare data
    df['T_in_lagged'] = df['T_in'].shift(1)
    df.dropna(inplace=True)

    features = ['T_in_lagged', 'T_out', 'P_heat', 'Q_solar']
    target = 'T_in'

    # Split data
    cal_size = int(0.5 * len(df)) # Use 50% for calibration, 50% for test
    df_cal = df.iloc[:cal_size]
    df_test = df.iloc[cal_size:]

    # Fit linear model on the first part of the data (can be seen as part of training)
    linear_model = LinearRegression().fit(df[features], df[target])

    # Load the trained residual NN
    nn_model = ResidualNN(input_size=len(features))
    nn_model.load_state_dict(torch.load(nn_model_path))
    nn_model.eval()

    # --- Calibration Step ---
    print("Calibrating uncertainty bands...")
    X_cal = df_cal[features]
    y_cal = df_cal[target]

    hybrid_model = LinearHybridModel(linear_model, nn_model)
    cal_preds = hybrid_model.predict(X_cal)

    non_conformity_scores = np.abs(y_cal - cal_preds)

    alpha = 0.1
    n = len(df_cal)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    q_hat = np.quantile(non_conformity_scores, min(q_level, 1.0), method='higher')
    print(f"Calibration complete. q_hat = {q_hat:.4f}")

    # Save q_hat for the MPC
    with open('src/control/q_hat.json', 'w') as f:
        json.dump({'q_hat': q_hat}, f)

    # --- Evaluation Step ---
    print("\nEvaluating on test set...")
    X_test = df_test[features]
    y_test = df_test[target]

    test_preds = hybrid_model.predict(X_test)

    lower_bound = test_preds - q_hat
    upper_bound = test_preds + q_hat

    coverage = np.mean((y_test >= lower_bound) & (y_test <= upper_bound))
    print(f"Empirical Coverage on Test Set (target 90%): {coverage:.4f}")

    # Plot results
    plt.figure(figsize=(15, 7))
    plot_len = min(len(df_test), 1000)
    plt.plot(df_test.index[:plot_len], y_test.iloc[:plot_len], 'k-', label='Actual Temperature')
    plt.plot(df_test.index[:plot_len], test_preds[:plot_len], 'r--', label='Hybrid Prediction')
    plt.fill_between(df_test.index[:plot_len], lower_bound[:plot_len], upper_bound[:plot_len],
                     color='red', alpha=0.2, label='90% Prediction Band')
    plt.title('Conformal Bands with Linear Hybrid Model')
    plt.legend()
    plt.grid(True)
    plt.savefig('linear_hybrid_conformal_bands.png')
    print("Evaluation plot saved to linear_hybrid_conformal_bands.png")

if __name__ == '__main__':
    main()
