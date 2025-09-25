import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import torch
from tqdm import tqdm

from src.load_data import load_and_clean_data
from src.modeling.neural_net import ResidualNN # Updated import
from src.control.mpc import MPCController

class SimulationWorld:
    def __init__(self, linear_model_params, nn_model):
        self.params = linear_model_params
        self.nn_model = nn_model
        self.nn_model.eval()

    def step(self, T_in_current, P_heat_current, T_out_current, Q_solar_current):
        linear_pred = (self.params['A'] * T_in_current +
                       self.params['B_u'] * P_heat_current +
                       self.params['B_d1'] * T_out_current +
                       self.params['B_d2'] * Q_solar_current +
                       self.params['C'])

        features = torch.tensor([[T_in_current, T_out_current, P_heat_current, Q_solar_current]], dtype=torch.float32)
        with torch.no_grad():
            residual = self.nn_model(features).item()

        return linear_pred + residual

def main():
    print("Loading all components for simulation...")
    df = load_and_clean_data('data/building_data.csv')
    nn_model_path = 'src/modeling/residual_nn.pth'
    linear_model_params_path = 'src/control/linear_model_params.json'
    q_hat_path = 'src/control/q_hat.json'

    with open(linear_model_params_path, 'r') as f:
        linear_params = json.load(f)
    with open(q_hat_path, 'r') as f:
        q_hat = json.load(f)['q_hat']

    nn_model = ResidualNN(input_size=4)
    nn_model.load_state_dict(torch.load(nn_model_path))

    world = SimulationWorld(linear_params, nn_model)
    mpc_controller = MPCController(linear_model_params_path, N=36)

    test_split_idx = int(0.8 * len(df))
    df_test = df.iloc[test_split_idx : test_split_idx + 500]
    print(f"Running simulation on a smaller test set of {len(df_test)} steps.")

    num_steps = len(df_test)
    T_in_history = np.zeros(num_steps)
    P_heat_history = np.zeros(num_steps)

    T_in_current = df_test['T_in'].iloc[0]
    T_in_history[0] = T_in_current

    scenarios = [-q_hat, 0, q_hat]

    print("Starting final MPC simulation...")
    for k in tqdm(range(num_steps - 1)):
        d_forecast = df_test[['T_out', 'Q_solar']].iloc[k : k + mpc_controller.N].values
        if len(d_forecast) < mpc_controller.N:
            d_forecast = np.vstack([d_forecast, np.tile(d_forecast[-1], (mpc_controller.N - len(d_forecast), 1))])

        P_heat_optimal = mpc_controller.control(
            T_in_current,
            d_forecast,
            scenarios,
            weights={'rho': 1.0, 'alpha': 1e-5, 'beta': 1e-3}
        )

        P_heat_history[k] = P_heat_optimal if P_heat_optimal is not None and not np.isnan(P_heat_optimal) else 0.0

        T_in_current = world.step(
            T_in_current,
            P_heat_history[k],
            df_test['T_out'].iloc[k],
            df_test['Q_solar'].iloc[k]
        )
        T_in_history[k+1] = T_in_current

    df_results = pd.DataFrame({
        'T_in_actual': df_test['T_in'],
        'T_out': df_test['T_out'],
        'Q_solar': df_test['Q_solar'],
        'T_in_mpc': T_in_history,
        'P_heat_mpc': P_heat_history
    }, index=df_test.index)

    df_results.to_csv('simulation_results.csv')
    print("\nSimulation results saved to simulation_results.csv")

    plt.figure(figsize=(15, 10))

    plt.subplot(2, 1, 1)
    plt.plot(df_results.index, df_results['T_in_mpc'], label='MPC Controlled Temp', color='red', linestyle='--')
    plt.axhline(20, color='grey', linestyle='--', label='Comfort Zone (20-22°C)')
    plt.axhline(22, color='grey', linestyle='--')
    plt.title('MPC Control Performance')
    plt.ylabel('Temperature (°C)')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 1, 2)
    plt.plot(df_results.index, df_results['P_heat_mpc'], label='MPC Heating Power', color='orange', drawstyle='steps-post')
    plt.ylabel('Power (W)')
    plt.xlabel('Time')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('final_mpc_simulation.png')
    print("Final simulation results plot saved to final_mpc_simulation.png")

if __name__ == '__main__':
    main()
