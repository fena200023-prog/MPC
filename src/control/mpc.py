import cvxpy as cp
import numpy as np
import sys
import json

class MPCController:
    """
    Model Predictive Controller using a simple linearized model.
    """
    def __init__(self, linear_model_params_path, N=24, T_set=21.0, P_max=8000):
        """
        Initializes the MPC controller.

        Args:
            linear_model_params_path (str): Path to the JSON file with linear model parameters.
            N (int): The prediction horizon (number of steps).
            T_set (float): The desired temperature setpoint.
            P_max (float): The maximum heating power.
        """
        self.N = N
        self.T_set = T_set
        self.P_max = P_max

        with open(linear_model_params_path, 'r') as f:
            self.params = json.load(f)

    def control(self, T_in_current, d_forecast, scenarios, weights):
        """
        Solves the MPC optimization problem for the current state.

        Args:
            T_in_current (float): The current indoor temperature.
            d_forecast (np.array): Forecast of disturbances [T_out, Q_solar] for horizon N.
            scenarios (list): A list of residual scenarios (e.g., [-q_hat, 0, +q_hat]).
            weights (dict): Dictionary of weights for the cost function (rho, alpha, beta).
        """
        u = cp.Variable(self.N, name='P_heat') # Control inputs (heating power)

        rho, alpha, beta = weights['rho'], weights['alpha'], weights['beta']
        rho_slack = 1e6 # High penalty for comfort violations

        cost = 0
        constraints = []

        for s in scenarios:
            T_in_s = cp.Variable(self.N + 1, name=f'T_in_s{s}')
            slack_lower = cp.Variable(self.N, name=f'slack_lower_s{s}', nonneg=True)
            slack_upper = cp.Variable(self.N, name=f'slack_upper_s{s}', nonneg=True)

            constraints.append(T_in_s[0] == T_in_current)

            for k in range(self.N):
                T_out_k = d_forecast[k, 0]
                Q_solar_k = d_forecast[k, 1]

                # Linear model dynamics: T_k+1 = a*T_k + b_u*u_k + b_d1*T_out_k + b_d2*Q_solar_k + C + residual
                constraints.append(
                    T_in_s[k+1] == self.params['A'] * T_in_s[k] +
                                 self.params['B_u'] * u[k] +
                                 self.params['B_d1'] * T_out_k +
                                 self.params['B_d2'] * Q_solar_k +
                                 self.params['C'] + s
                )

                # Soft comfort constraints
                constraints.append(T_in_s[k+1] >= 20.0 - slack_lower[k])
                constraints.append(T_in_s[k+1] <= 22.0 + slack_upper[k])

            # Add scenario cost to total cost
            cost += (1 / len(scenarios)) * (
                rho * cp.sum_squares(T_in_s[1:] - self.T_set) +
                rho_slack * (cp.sum(slack_lower) + cp.sum(slack_upper))
            )

        # Add energy and smoothness costs
        cost += alpha * cp.sum(u)
        cost += beta * cp.sum_squares(u[1:] - u[:-1])

        # Actuator constraints
        constraints += [u >= 0, u <= self.P_max]

        try:
            problem = cp.Problem(cp.Minimize(cost), constraints)
            problem.solve(solver=cp.OSQP, warm_start=True, verbose=False)

            if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE] and u.value is not None:
                return u.value[0]
            else:
                print(f"MPC problem not solved (status: {problem.status}). Returning 0 power.", file=sys.stderr)
                return 0.0
        except Exception as e:
            print(f"MPC solver failed with error: {e}", file=sys.stderr)
            return 0.0
