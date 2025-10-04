# ELECTRA: A Cartesian Network for 3D Charge Density Prediction with Floating Orbitals
#### * Note this version has been anonymized for submission. The final paper will contain a true github URL which can be pulled directly.
This repository contains the code used in training and performing experiments with the Electronic Tensor Reconstruction Algorithm.

Note that the paper version of ELECTRA is trained on CUDA architecture, and thus requires a GPU to evaluate and train. 
Running the code on CPU will be very slow.

To train an ELECTRA agent, first download the QM9 Density files from:

https://data.dtu.dk/articles/dataset/QM9_Charge_Densities_and_Energies_Calculated_with_VASP/16794500

and unpack these to the .lz4 format into the main folder in a new folder called QM9_Densities/Full. 

The json file at data_splits/datasplits_full.json will automatically load the standard training, test and validation files once this folder has been created.

## Installation
ELECTRA was trained using Python 3.9. 
Create a conda environment and clone the repo:
1. ```sh
   git clone ANONYMOUS
   ```
2. Install requirements packages
   ```sh
   pip install -r requirements.txt
   ```
3. Navigate to the main folder and:
   ```sh
   pip install -e .
   ```

## Usage
The folder structure and paths for using ELECTRA should automatically be set up if you perform the steps above correctly.
However, folder structure can also be controlled manually, mainly if you want to use a different base path (see the yaml config files).

The code will automatically detect if CUDA is available, in which case it will use the HPC config (hpc_config.yaml), which corresponds to the one used to train ELECTRA.
Otherwise, it will use the config.yaml file, which is significantly less demanding and can be used to debug even on CPU.
