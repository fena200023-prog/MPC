import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import torch
from tqdm import tqdm

from src.load_data import load_and_clean_data
from src.modeling.hybrid_model import HybridModel
from src.uncertainty.conformal import ConformalCalibrator
from src.control.mpc import MPCController

def run_simulation(df, hybrid_model, controller, calibrator):
    """
    Runs a closed-loop simulation of the MPC controller.
    """
    num_steps = len(df)
    T_in_history = np.zeros(num_steps)
    P_heat_history = np.zeros(num_steps)

    T_in_current = df['T_in'].iloc[0]
    T_wall_current = T_in_current

    T_in_history[0] = T_in_current

    scenarios = [-calibrator.q_hat, 0, calibrator.q_hat]

    print("Starting MPC simulation...")
    for k in tqdm(range(num_steps - 1)):
        d_forecast = df[['T_out', 'Q_solar']].iloc[k : k + controller.N].values
        if len(d_forecast) < controller.N:
            d_forecast = np.vstack([d_forecast, np.tile(d_forecast[-1], (controller.N - len(d_forecast), 1))])

        P_heat_optimal = controller.control(
            T_in_current,
            d_forecast,
            scenarios,
            weights={'rho': 1.0, 'alpha': 1e-5, 'beta': 1e-3}
        )

        # Robustly handle solver output
        if P_heat_optimal is None or np.isnan(P_heat_optimal):
            P_heat_history[k] = 0.0
        else:
            P_heat_history[k] = P_heat_optimal

        sim_input_df = df.iloc[[k]].copy()
        sim_input_df['P_heat'] = P_heat_history[k]
        sim_input_df['T_in_lagged'] = T_in_current

        next_state_pred = hybrid_model.predict(sim_input_df, T_in_current, T_wall_current)

        T_in_current = next_state_pred['T_hybrid_pred'].iloc[0]
        T_wall_current = next_state_pred['T_wall_rc'].iloc[0]

        T_in_history[k+1] = T_in_current

    df_results = pd.DataFrame({
        'T_in_actual': df['T_in'],
        'T_in_mpc': T_in_history,
        'P_heat_mpc': P_heat_history
    }, index=df.index)

    return df_results

def main():
    print("Loading data and models...")
    df = load_and_clean_data('data/building_data.csv')
    rc_params_path = 'src/modeling/rc_params.json'
    nn_model_path = 'src/modeling/hybrid_nn.pth'
    linear_model_params_path = 'src/control/linear_model_params.json'

    hybrid_model = HybridModel(rc_params_path, nn_model_path)

    df['T_in_lagged'] = df['T_in'].shift(1)
    rc_predictions = hybrid_model.rc_model.predict(df, df['T_in'].iloc[0], df['T_in'].iloc[0])
    df['residual'] = df['T_in'] - rc_predictions['T_in_rc']
    df.dropna(inplace=True)

    cal_size = int(0.4 * len(df))
    df_cal = df.iloc[:cal_size]
    df_test = df.iloc[cal_size:]

    print(f"Train size: (implicitly used before), Calib size: {len(df_cal)}, Test size: {len(df_test)}")

    features = ['T_in_lagged', 'T_out', 'P_heat', 'Q_solar']

    X_cal = torch.tensor(df_cal[features].values, dtype=torch.float32)
    y_cal_residuals = torch.tensor(df_cal['residual'].values, dtype=torch.float32).view(-1, 1)

    print("Calibrating model...")
    calibrator = ConformalCalibrator(hybrid_model, X_cal, y_cal_residuals, alpha=0.1)

    mpc_controller = MPCController(linear_model_params_path, N=36)

    df_sim_results = run_simulation(df_test, hybrid_model, mpc_controller, calibrator)

    plt.figure(figsize=(15, 10))

    plt.subplot(2, 1, 1)
    plt.plot(df_sim_results.index, df_sim_results['T_in_actual'], label='Original Temp (No Control)', color='black', alpha=0.7)
    plt.plot(df_sim_results.index, df_sim_results['T_in_mpc'], label='MPC Controlled Temp', color='red', linestyle='--')
    plt.axhline(20, color='grey', linestyle='--', label='Comfort Zone (20-22°C)')
    plt.axhline(22, color='grey', linestyle='--')
    plt.title('MPC Control Performance')
    plt.ylabel('Temperature (°C)')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(df_sim_results.index, df_sim_results['P_heat_mpc'], label='MPC Heating Power', color='orange', drawstyle='steps-post')
    plt.ylabel('Power (W)')
    plt.xlabel('Time')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('mpc_simulation_results.png')
    print("\nSimulation results plot saved to mpc_simulation_results.png")

if __name__ == '__main__':
    main()
