# data_generate.py
import numpy as np
import pandas as pd

np.random.seed(42)

rows = []

def generate_block(v_min, v_max, i_min, i_max, samples):
    for _ in range(samples):
        v = np.random.uniform(v_min, v_max)
        i = np.random.uniform(i_min, i_max)
        p = v * i
        e = p * np.random.uniform(0.0002, 0.002)  # smooth energy growth
        rows.append([v, i, p, e])

# Battery mode
generate_block(7, 15, 0.1, 5, 3000)

# Normal grid
generate_block(180, 260, 0.2, 25, 6000)

# High voltage
generate_block(260, 450, 0.2, 25, 4000)

df = pd.DataFrame(rows, columns=["voltage", "current", "power", "energy"])
df.to_csv("normal_training_data.csv", index=False)

print("Normal training dataset generated:", df.shape)