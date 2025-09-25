import pandas as pd
import numpy as np
import json
import torch
from tqdm import tqdm

from src.run_linear_mpc_simulation import SimulationWorld
from src.modeling.neural_net import ResidualNN # Updated import

def simulate_thermostat(df, world):
    """
    Simulates a simple on/off thermostat controller.
    """
    print("Simulating baseline on/off thermostat...")
    num_steps = len(df)
    T_in_history = np.zeros(num_steps)
    P_heat_history = np.zeros(num_steps)

    T_in_current = df['T_in_actual'].iloc[0]
    T_in_history[0] = T_in_current

    P_max = 8000

    for k in tqdm(range(num_steps - 1)):
        if T_in_current < 20.5:
            P_heat_history[k] = P_max
        elif T_in_current > 21.5:
            P_heat_history[k] = 0
        else:
            P_heat_history[k] = P_heat_history[k-1] if k > 0 else 0

        T_in_current = world.step(
            T_in_current,
            P_heat_history[k],
            df['T_out'].iloc[k],
            df['Q_solar'].iloc[k]
        )
        T_in_history[k+1] = T_in_current

    return pd.DataFrame({
        'T_in_thermostat': T_in_history,
        'P_heat_thermostat': P_heat_history
    }, index=df.index)

def calculate_metrics(df_results, temp_col, power_col):
    """
    Calculates key performance metrics for a given controller.
    """
    dt_hours = (df_results.index[1] - df_results.index[0]).total_seconds() / 3600.0

    comfort_violations = (
        np.maximum(0, 20 - df_results[temp_col]) +
        np.maximum(0, df_results[temp_col] - 22)
    ).sum() * dt_hours

    total_energy_kwh = (df_results[power_col].sum() * dt_hours) / 1000.0

    peak_power_kw = df_results[power_col].max() / 1000.0

    return {
        'Comfort Violations (degree-hours)': comfort_violations,
        'Total Energy (kWh)': total_energy_kwh,
        'Peak Power (kW)': peak_power_kw
    }

def main():
    df_mpc = pd.read_csv('simulation_results.csv', index_col=0, parse_dates=True)

    with open('src/control/linear_model_params.json', 'r') as f:
        linear_params = json.load(f)
    nn_model = ResidualNN(input_size=4)
    nn_model.load_state_dict(torch.load('src/modeling/residual_nn.pth'))

    world = SimulationWorld(linear_params, nn_model)
    df_thermostat = simulate_thermostat(df_mpc, world)

    metrics_mpc = calculate_metrics(df_mpc, 'T_in_mpc', 'P_heat_mpc')
    metrics_thermostat = calculate_metrics(df_thermostat, 'T_in_thermostat', 'P_heat_thermostat')

    print("\n--- Controller Performance Comparison ---")
    metrics_df = pd.DataFrame({'MPC': metrics_mpc, 'Thermostat': metrics_thermostat})
    print(metrics_df.round(2).to_string())

if __name__ == '__main__':
    main()
