"""
This file was used to normalize and preprocess the data used to train the model
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# Load data
input_path = " "

data = pd.read_csv(input_path, encoding ='ISO-8859-1')


# Changing column names
data.columns = [
    "Protein",
    "Sequence_len",
    "Mass",
    "Aminoacid",
    "Aminoacid_position",
    "If_catalytic",
    "conservation"

]

# Changing the value of "If_catalytic" to 1 ("Yes") and 0 ("No")
data["If_catalytic"] = data["If_catalytic"].map({"Tak": 1, "Nie": 0})

# presentation of data in kDa
data['Mass'] = data['Mass'] / 1000


print(data[["Sequence_len", "Aminoacid_position", "Mass"]].dtypes)
print(data[["Sequence_len", "Aminoacid_position", "Mass"]].head())

# Column normalization: Sequence_len, Aminoacid_position
scaler = MinMaxScaler()
data[["Sequence_len", "Aminoacid_position","Mass"]] = scaler.fit_transform(
    data[["Sequence_len", "Aminoacid_position","Mass"]]
)

# Round numbers to a maximum of 6 decimal places
data = data.round(6)

# Saving modified data to a file
output_path = " "
data.to_csv(output_path, index=False)

print("Data processing completed. File saved to:", output_path)
