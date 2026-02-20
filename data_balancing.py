
"""
This file was used to balance the data to compensate for the imbalance between the minority
class (catalytic amino acids) and the majority class (non-catalytic amino acids).
"""
import pandas as pd
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import LabelEncoder

# Load data
data = pd.read_csv(" ")

# Removing duplicates
data = data.drop_duplicates()

# Checking and clearing data in 'If_catalytic'
print(data['If_catalytic'].unique())
data['If_catalytic'] = data['If_catalytic'].astype(int)

# Coding of non-numeric columns: 'protein'
Protein = LabelEncoder()
data['Protein'] = Protein.fit_transform(data['Protein'])

# Separation of input (X) and output (y) variables
X = data.drop(columns=['If_catalytic'])  # All columns except 'If_catalytic'
y = data['If_catalytic']  # target column

# Debugging before SMOTE
print("Data check before SMOTE:")
print(X.head())
print(y.head())
print(y.value_counts())

#  SMOTE
smote = SMOTE(sampling_strategy=0.1, random_state=42)  # 10% minority class
X_smote, y_smote = smote.fit_resample(X, y)

# Combine the resulting data into a DataFrame
dane_smote = pd.concat([pd.DataFrame(X_smote, columns=X.columns), pd.DataFrame(y_smote, columns=['If_catalytic'])], axis=1)

# Displaying the schedule after SMOTE
print("\nClass distribution 'If_catalytic' after SMOTE:")
print(dane_smote['If_catalytic'].value_counts())

# Distribution visualization
def draw_word_chart(y, Title):
    counts = y.value_counts()
    total = counts.sum()

    plt.figure(figsize=(6, 4))
    bars = counts.plot(kind='bar', color=['blue', 'orange'], alpha=0.8)

    for i, count in enumerate(counts):
        percent = (count / total) * 100
        plt.text(i, count + total * 0.02, f'{percent:.1f}%', ha='center', fontsize=10, color='black')

    plt.title(Title)
    plt.xlabel('Variable values "If_catalytic"')
    plt.ylabel('Number of samples')
    plt.xticks(ticks=[0, 1], labels=['Nie', 'Tak'], rotation=0)
    plt.ylim(0, max(counts) * 1.1)
    plt.show()

# SMOTE Before and After Visualization
draw_word_chart(y, 'Class distribution "If_catalytic" before SMOTE')
draw_word_chart(dane_smote['If_catalytic'], 'Class distribution "If_catalytic" after SMOTE')

# Saving the resulting data to a CSV file
dane_smote.to_csv(" ", index=False)

# Counting the number of records in the output file
total_records = dane_smote.shape[0]
print(f'\nTotal number of records in the file after SMOTE: {total_records}')