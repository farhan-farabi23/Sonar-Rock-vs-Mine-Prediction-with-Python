# Sonar Rock vs Mine Prediction with Python

A machine learning project that classifies sonar signals as either a **rock** or a **mine** using Logistic Regression.

Sonar (Sound Navigation and Ranging) sends sound pulses underwater and analyzes the signals that bounce back. Metal objects such as mines and natural rocks reflect these signals differently. This project trains a binary classifier to tell the two apart from the returned signal values.

## Dataset

- **Source:** [Submarine Sonar Rock or Mine Dataset (Kaggle)](https://www.kaggle.com/datasets/taseermehboob9/submarine-sonar-rock-or-mine-dataset)
- **Size:** 208 samples, 60 numeric features, 1 label column
- **Features:** Each of the 60 values is the energy of the sonar signal within a particular frequency band, normalized to the range 0.0 to 1.0.
- **Labels:**
  - `M`: Mine (111 samples)
  - `R`: Rock (97 samples)

The classes are fairly balanced, so accuracy is a reasonable starting metric.

## Project Workflow

1. **Import dependencies**: NumPy, pandas, scikit-learn
2. **Load and inspect the data**: shape, summary statistics, class counts, per-class feature means
3. **Separate features and labels**: 60 feature columns (`X`) and the `M`/`R` label (`Y`)
4. **Train/test split**: 80% training (166 samples) and 20% testing (42 samples), stratified by label with `random_state=1`
5. **Train the model**: `LogisticRegression` from scikit-learn
6. **Evaluate**: accuracy on the training and test sets
7. **Predictive system**: feed in a single 60-value sonar reading and get a "Rock" or "Mine" prediction

## Results

The data was split 80% for training and 20% for testing.

| Dataset  | Accuracy               | Rounded |
|----------|------------------------|---------|
| Training | 0.8433734939759037     | 84.3%   |
| Test     | 0.6904761904761905     | 69.0%   |

The gap between training and test accuracy suggests the model overfits somewhat, which is expected with such a small dataset (208 samples against 60 features). See [Possible Improvements](#possible-improvements).

## Getting Started

### Prerequisites

- Python 3.8+
- Jupyter Notebook, JupyterLab, or Google Colab

### Installation

```bash
git clone https://github.com/farhan-farabi23/Sonar-Rock-vs-Mine-Prediction-with-Python.git
cd Sonar-Rock-vs-Mine-Prediction-with-Python
pip install numpy pandas scikit-learn jupyter
```

### Running the notebook

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/taseermehboob9/submarine-sonar-rock-or-mine-dataset) and save it as `sonar.csv`.
2. The notebook was written in Google Colab and reads the file from `/content/sonar.csv`. If you run it locally, change that path in the data-loading cell, for example:

   ```python
   sonar_data = pd.read_csv('sonar.csv', header=None)
   ```

   The CSV has no header row, so `header=None` is required.
3. Launch Jupyter and run the notebook from top to bottom:

   ```bash
   jupyter notebook sonar_rock_vs_mine_prediction.ipynb
   ```

## Example: Making a Prediction

The final cells of the notebook take one sonar reading (60 values), convert it to a NumPy array, reshape it to a single sample, and predict:

```python
input_data = (0.0131, 0.0387, 0.0329, ...)  # 60 values
input_data_as_numpy_array = np.asarray(input_data)
input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

prediction = model.predict(input_data_reshaped)

if prediction[0] == "R":
    print("This is a Rock")
else:
    print("This is a Mine")
```

## Repository Structure

```
.
├── sonar_rock_vs_mine_prediction.ipynb   # Main notebook (analysis, training, evaluation, prediction)
└── README.md
```

The dataset (`sonar.csv`) is not included here, so download it from Kaggle using the link above.

## Technologies Used

- Python
- NumPy
- pandas
- scikit-learn

## Possible Improvements

- Scale the features (for example with `StandardScaler`) before training
- Tune Logistic Regression hyperparameters such as the regularization strength `C`
- Use k-fold cross-validation for a more reliable estimate on such a small dataset
- Report precision, recall, and a confusion matrix, since misclassifying a mine as a rock is costlier than the reverse
- Compare other models such as SVM, Random Forest, k-NN, or Gradient Boosting

## Acknowledgments

- Dataset: [Submarine Sonar Rock or Mine Dataset on Kaggle](https://www.kaggle.com/datasets/taseermehboob9/submarine-sonar-rock-or-mine-dataset)
