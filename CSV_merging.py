"""
This file allows you to combine data describing protein and amino acid characteristics with data obtained from the
"conservation_form_fasta.py" file. The result is data describing protein and amino acid characteristics,
 as well as the evolutionary conservation of individual amino acids.

"""

import csv

# Function for loading a CSV file into a list
def read_csv_to_list(filename):
    with open(filename, 'r', encoding='ISO-8859-1') as file:
        reader = csv.reader(file)
        data = [row for row in reader]
    return data

# Function to split numbers in one row into separate rows (the model calculating conservation prints the results in one row)
def split_values_to_rows(filename):
    with open(filename, 'r', encoding='ISO-8859-1') as file:
        lines = file.readlines()
    values = []
    for line in lines:

# Separate values in a line

        for value in line.split():
            values.append([value])
    return values

# Function to combine two lists into one

def merge_lists_by_row(file1_data, file2_data):
    if len(file1_data) != len(file2_data):
        raise ValueError("The number of lines in both files must match!")
    merged_data = [file1_row + file2_row for file1_row, file2_row in zip(file1_data, file2_data)]
    return merged_data

# Function to save combined data to a CSV file
def write_to_csv(filename, data):
    with open(filename, 'w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(data)

# Input and output file names
file2 = " " # Replace with the name of the first CSV file
file1 = " "  # Replace with the name of the second CSV file
output_file = ' '  # Name of the output file

# Loading data from files
file1_data = read_csv_to_list(file1)
file2_data = split_values_to_rows(file2)

# Data merging
merged_data = merge_lists_by_row(file1_data, file2_data)

# Saving data to a file
write_to_csv(output_file, merged_data)

print(f"The resulting file is saved as: {output_file}")