import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import json

from src.load_data import load_and_clean_data

def main():
    """
    Fits a simple linear model for use in the MPC controller.
    Model form: T_in(k+1) = a*T_in(k) + b1*T_out(k) + b2*P_heat(k) + b3*Q_solar(k) + intercept
    """
    print("Loading data for linear model fitting...")
    df = load_and_clean_data('data/building_data.csv')

    # Prepare features and target
    df['T_in_lagged'] = df['T_in'].shift(1)
    df.dropna(inplace=True)

    features = ['T_in_lagged', 'T_out', 'P_heat', 'Q_solar']
    target = 'T_in'

    X = df[features]
    y = df[target]

    # Fit the linear regression model
    print("Fitting linear model...")
    reg = LinearRegression().fit(X, y)

    # Extract parameters
    # T_in(k+1) = A*T_in(k) + B_u*P_heat(k) + B_d*[T_out(k), Q_solar(k)] + C
    params = {
        'A': reg.coef_[0],           # Coeff for T_in_lagged
        'B_u': reg.coef_[2],         # Coeff for P_heat
        'B_d1': reg.coef_[1],        # Coeff for T_out
        'B_d2': reg.coef_[3],        # Coeff for Q_solar
        'C': reg.intercept_
    }

    print("\n--- Fitted Linear Model Parameters ---")
    print(params)

    # Save parameters to a file
    with open('src/control/linear_model_params.json', 'w') as f:
        json.dump(params, f, indent=4)
    print("\nLinear model parameters saved to src/control/linear_model_params.json")

if __name__ == '__main__':
    main()
