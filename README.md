# Machine Learning Model for Oyster Sexual Status Classification

This repository contains the Python scripts used for building, validating, and visualizing a logistic regression model. The model predicts the sexual status of oysters based on the expression ratio of *Dmrt1* and *Foxl2*.

## Requirements
You need Python 3.8+ and the following libraries:
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn

## Usage
1. Ensure your input data (`input.csv`) contains columns: `Dmrt1_expression`, `Foxl2_expression`, and `sex` (male/female).
2. Run the script:
   `python model_training.py`

All generated figures (PDF) and the trained model will be saved in the `results_logratio` folder.
