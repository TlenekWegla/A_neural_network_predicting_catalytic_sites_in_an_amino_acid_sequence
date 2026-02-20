# A-neural-network-predicting-catalytic-sites-in-an-amino-acid-sequence
This repository contains the work related to my bachelor's thesis. It contains the files that make up the pipeline, starting with downloading proteins data from the [Uniprot database](https://www.uniprot.org/), through data preprocessing, including preparing the data in tabular form, normalization, examining correlations, and data balancing.The next steps involved using an [external model to calculate an additional attribute – evolutionary conservation](https://github.com/waylandy/kibby) – and finally, training the model using a multilayer perceptron.

### Data

I created the protein database based on manual selection, allowing me to present the broadest possible picture of their diversity in terms of class, subclasses, and length, while maintaining a small number of records.

For my thesis, I tested two sets. The smaller set of approximately 150 proteins performed better, so I'm including below a link generated on Uniprot for download (JSON format):

https://rest.uniprot.org/uniprotkb/stream?format=json&query=((taxonomy_id:2759)) AND (model_organism:9606) AND (proteins_with:2)

### !! Important !!

To properly prepare the data in accordance with my pipeline, specifically step no. 2, it is necessary to download the repository below and follow the contained README.

### Download this repository

git clone https://github.com/waylandy/kibby
cd kibby

### Install Python dependencies (specific versions are in environment.yml)

python3 -m pip install numpy pandas matplotlib torch
python3 -m pip install fair-esm transformers

### Example 1: estimate the residue conservation of each sequence in a FASTA file

python3 conservation_from_fasta.py sample_data/sequences.fasta sample_data/conservation.csv

### Optional program for example 2

sudo apt install dssp

### Example 2: estimate conservation for UniProt sequences, map values to AlphaFold models, and make annotated figures

python3 conservation_from_uniprot.py sample_data/uniprot.txt sample_data/annotated_outputs

## Technologies and libraries used

### Environment & Language
- Python 3.11
- PyCharm Community Edition 2024.3.1.1

### Libraries
- joblib == 1.4.2
- optuna == 4.5.0
- numpy == 2.0.2
- pandas == 2.2.3
- matplotlib == 3.9.3
- tensorflow == 2.18.0
- scikit-learn == 1.6.1

## Sequence of using the pipeline and launching

1. Data download  
Downloads JSON protein data from the UniProt database and converts it into tabular form.  
Note: FASTA files must be downloaded separately to calculate evolutionary conservation.

2. conservation_from_fasta  
Runs a model calculating sequence conservation using FASTA data.  
Usage: python3 conservation_from_fasta.py input_fasta output_csv [options]

3. CSV_merging  
Combines protein and amino acid features with evolutionary conservation values.

4. Normalization  
Normalization and preprocessing of data used to train the model.

5. data_balancing  
Balances the dataset to compensate for class imbalance between catalytic and non-catalytic amino acids.

6. Model training  
Training a neural network. Hyperparameter optimization is performed using Optuna.

## Results

Below are the final network results and hyperparameter configurations that enabled stable training. The validation phase showed minor fluctuations, which were quickly compensated for.

### Hyperparameters
n_hidden = 5  
n_neurons = 128  
dropout = 0.023165876401786082  
lr = 0.003944045088706633  
batch_size = 256

### Accuracy measures (based on the confusion matrix)

Accuracy: 0.9459  
Precision (PPV): 0.6564  
Recall (Sensitivity): 0.8489  
F1-score: 0.7403  
Specificity (TNR): 0.9556  
Balanced Accuracy: 0.9022  
MCC: 0.7180

## Project status – finished

The project is considered complete. Although the MCC metric may appear moderate, a literature review shows that similar approaches to catalytic site prediction typically achieve accuracies between 50% and 80%. Therefore, the results obtained can be considered satisfactory.

## Sources of research

1. Ghersi, D., & Sanchez, R. (2009). EasyMIFS and SiteHound: A toolkit for the identification of ligand-binding sites in protein structures. Bioinformatics, 25(23), 3185–3186. https://doi.org/10.1093/bioinformatics/btp562

2. Capra, J. A., et al. (2009). Predicting protein ligand binding sites by combining evolutionary sequence conservation and 3D structure. PLoS Computational Biology, 5(12), e1000585. https://doi.org/10.1371/journal.pcbi.1000585

3. Yang, J., Roy, A., & Zhang, Y. (2013). Protein-ligand binding site recognition using complementary binding-specific substructure comparison and sequence profile alignment. Bioinformatics, 29(20), 2588–2595. https://doi.org/10.1093/bioinformatics/btt44744

4. Krivák, R., & Hoksza, D. (2018). P2Rank: Machine learning based tool for rapid and accurate prediction of ligand binding sites from protein structure. Journal of Cheminformatics, 10(1), 39. https://doi.org/10.1186/s13321-018-0293-9

5. Jiménez, J., et al. (2017). DeepSite: Protein-binding site predictor using 3D-convolutional neural networks. Bioinformatics, 33(19), 3036–3042. https://doi.org/10.1093/bioinformatics/btx350

6. Le Guilloux, V., Schmidtke, P., & Tufféry, P. (2009). Fpocket: An open source platform for ligand pocket detection. BMC Bioinformatics, 10, 168. https://doi.org/10.1186/1471-2105-10-168
