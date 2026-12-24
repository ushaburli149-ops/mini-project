import pandas as pd
import numpy as np
from pathlib import Path

# Set random seed
np.random.seed(42)

# Number of farm records
n = 150

# Generate synthetic farm data
data = {
    "farm_id": [f"FARM{i:03d}" for i in range(1, n + 1)],

    "district": np.random.choice(
        ["Vizianagaram", "Visakhapatnam",
         "Srikakulam", "Guntur", "Krishna"], n
    ),

    "crop": np.random.choice(
        ["Paddy", "Wheat", "Sugarcane"], n
    ),

    "season": np.random.choice(
        ["Kharif", "Rabi"], n
    ),

    "rainfall_mm": np.random.randint(300, 1500, n),

    "fertilizer_kg": np.random.randint(40, 250, n),

    "yield_qtl": np.round(
        np.random.uniform(10, 60, n), 2
    )
}

# Convert data into a Pandas DataFrame
df = pd.DataFrame(data)

# Locate the project directory
project_dir = Path(__file__).resolve().parent

# Create the data folder if it does not exist
data_dir = project_dir / "data"
data_dir.mkdir(exist_ok=True)

# Save the dataset as a CSV file
file_path = data_dir / "crop_yield.csv"
df.to_csv(file_path, index=False)

print("Dataset generated successfully!")
print("Total records:", len(df))
print("File saved at:", file_path)