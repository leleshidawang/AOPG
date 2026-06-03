
## AOPG: A Short Peptide Antioxidant Activity Predictor

A self-supervised pre-trained graph neural network (GNN) for predicting the antioxidant activity of short peptides.

## 🛠️ 1. Installation

It is recommended to use a virtual environment (like Anaconda). Install the required dependencies via `pip`:

```bash
# Clone the repository
git clone https://github.com/leleshidawang/AOPG.git
cd AOPG

# Install dependencies
pip install -r requirements.txt
```

## 🚀 2. Quick Start (Run default data)

To train and evaluate the model using the default dataset (`00_cleaned_data_aop_3pep.csv`) with 20-fold cross-validation:

```bash
python AOPG_predictor.py
```
**Outputs:** 
Evaluation metrics and cross-validation predictions will be automatically saved in the `05_2d_pretrained_model/` directory.

## 🧪 3. Predict Your Own Sequences

You can easily use this project to predict the antioxidant activity of your own uncharacterized peptides.

1. **Prepare your data**: Create a `.csv` file containing a column named `Sample` (put your peptide sequences here). 
   *Note: The `Activity` column is optional. The model will still predict without it.*
2. **Modify the script**: Open `AOPG_predictor.py` and locate the `INFERENCE_CSV_PATH` variable at the top. Change it to your file path:
   ```python
   INFERENCE_CSV_PATH = "path/to/your_custom_dataset.csv"
   ```
3. **Run the script**: 
   ```bash
   python AOPG_predictor.py
   ```
4. **Get results**: The ensemble predictions for your custom sequences will be saved in a new folder named `010_csv_inference_results/`.

## 📂 Repository Structure

* `AOPG_predictor.py`: Main script for model training, evaluation, and inference.
* `002_2d_model_architecture.py`: Definition of the GNN architecture.
* `05_2d_pretrained_model/`: Contains the pre-trained weights (`best_2d_gnn_model.pth`).
* `00_cleaned_data_aop_3pep.csv`: Default dataset for downstream tasks.

