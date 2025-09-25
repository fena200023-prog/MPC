import pandas as pd
import numpy as np

def load_and_clean_data(filepath):
    """
    Loads the building data from a CSV file, cleans it, and prepares it for modeling.

    Args:
        filepath (str): The path to the CSV file.

    Returns:
        pd.DataFrame: A cleaned and prepared pandas DataFrame.
    """
    # Load the dataset
    df = pd.read_csv(filepath)

    # Convert 'Time' column to datetime objects
    df['Time'] = pd.to_datetime(df['Time'])

    # Set 'Time' as the index
    df.set_index('Time', inplace=True)

    # --- Data Cleaning and Feature Engineering ---

    # Average the indoor temperature readings (RTD sensors) to create a single zone temperature
    rtd_columns = [col for col in df.columns if col.startswith('RTD')]
    df['T_in'] = df[rtd_columns].mean(axis=1)

    # Rename key columns for easier access
    df.rename(columns={
        'Tout': 'T_out',
        'PhRad_actual_power': 'P_heat',
        'SolGlob': 'Q_solar'
    }, inplace=True)

    # Select the columns we'll use for the model
    # For now, we'll focus on the key variables. We can add more later (like wind).
    model_columns = ['T_in', 'T_out', 'P_heat', 'Q_solar']
    df_model = df[model_columns]

    # Simple forward fill for any missing values
    df_model.ffill(inplace=True)

    return df_model

if __name__ == '__main__':
    # This block will run if the script is executed directly
    # It demonstrates how to use the function and inspect the data
    filepath = 'data/building_data.csv'
    df = load_and_clean_data(filepath)

    print("--- Data Head ---")
    print(df.head())
    print("\n--- Data Info ---")
    df.info()
    print("\n--- Data Description ---")
    print(df.describe())
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
