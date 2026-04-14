import pandas as pd
import glob

folder = "/home/karmanya/cicids2017/"
files = glob.glob(folder + "*.csv")

dfs = []
for f in files:
    data = pd.read_csv(f, low_memory=False)
    
    # Find Label column
    label_col = None
    for col in data.columns:
        if col.strip().lower() == "label":
            label_col = col
            break
    if label_col is None:
        continue

    data.rename(columns={label_col: "Label"}, inplace=True)
    dfs.append(data)

df = pd.concat(dfs, ignore_index=True)
df.to_csv("final_dataset.csv", index=False)

print("Saved final_dataset.csv with shape:", df.shape)
