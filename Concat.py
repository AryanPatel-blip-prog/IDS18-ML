import pandas as pd
import numpy as np
import glob
import os

path = r'C:\Users\ARYAN\Desktop\RESEARCH\Implementation\Dataset'
output_file = os.path.join(path, "merged_dataset.csv")

all_files = glob.glob(os.path.join(path, "*.csv"))

print(f"Found {len(all_files)} files")

# First file (write with header)
first = True

for file in all_files:
    print(f"📂 Processing: {os.path.basename(file)}")
    
    for chunk in pd.read_csv(file, chunksize=100000, low_memory=False):
        
        # Basic cleaning
        chunk.columns = chunk.columns.str.strip()
        chunk.replace([np.inf, -np.inf], np.nan, inplace=True)
        chunk.dropna(inplace=True)
        
        # Append to CSV
        if first:
            chunk.to_csv(output_file, mode='w', index=False)
            first = False
        else:
            chunk.to_csv(output_file, mode='a', header=False, index=False)

print("\n✅ Merged dataset saved without memory crash!")