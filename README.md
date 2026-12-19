# insurance_DL
# Insurance Purchase Prediction (Deep Learning)

A small neural-network project that predicts whether a person will **buy insurance** based on their **age** and **affordability**. Built with TensorFlow/Keras in a Google Colab notebook.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/atharvabelkhode-bit/insurance_DL/blob/main/project.ipynb)

## Dataset

`insurance_data.csv` has 28 rows and 3 columns:

| Column             | Description                                     |
|--------------------|-------------------------------------------------|
| `age`              | Age of the person (18 to 62)                    |
| `affordibility`    | 1 if they can afford insurance, otherwise 0     |
| `bought_insurance` | Target: 1 if they bought insurance, otherwise 0 |

Sample:

| age | affordibility | bought_insurance |
|-----|---------------|------------------|
| 22  | 1             | 0                |
| 25  | 0             | 0                |
| 47  | 1             | 1                |
| 52  | 0             | 0                |
| 46  | 1             | 1                |

## Workflow

1. Load the CSV with pandas.
2. Split features (`age`, `affordibility`) and target (`bought_insurance`).
3. Train/test split: 80/20, `random_state=42` (22 train rows, 6 test rows).
4. Scale `age` by dividing by 100 so it sits in a similar range to `affordibility`.
5. Build a Keras `Sequential` model with sigmoid `Dense` layers (weights initialised to ones, biases to zeros).
6. Compile with the `adam` optimizer and `binary_crossentropy` loss, then train for 500 epochs.
7. Evaluate and predict on the test set.

## Tech Stack

- Python 3
- pandas, NumPy
- TensorFlow / Keras
- scikit-learn (`train_test_split`)
- Matplotlib
- Google Colab

## Results

After 500 epochs the training loss only dropped from about 0.739 to 0.679, and accuracy stayed at 0.50. On the test set the model scored loss 0.658 and accuracy 0.50. In other words, the model has not learned the pattern yet and performs at chance level.

## Known Issues and Next Steps

This is a learning project, and these are the main things to fix to get a meaningful model:

- **Test data is not scaled in the notebook.** `x_test_scaled` is used in the evaluation cell but the cell that creates it is missing. Create it the same way as the training set (`age / 100`).
- **Second layer is redundant.** Two stacked `Dense(1)` layers add no real capacity over a single sigmoid neuron. Use one `Dense(1, activation='sigmoid')` (logistic regression), or add a hidden layer such as `Dense(10, activation='relu')` before the output.
- **`input_shape` on the second layer is ignored** (Keras shows a warning). Use `keras.Input(shape=(2,))` as the first element instead.
- **Weights initialised to ones** make training start from a poor, symmetric point. Try the default initialisers.
- **Learning rate is too low** for this data. Try a larger one, for example `keras.optimizers.Adam(learning_rate=0.05)`.
- **Very small dataset** (28 rows, 6 test rows), so accuracy is very noisy. More data or cross-validation would give more reliable numbers.
- Column name `affordibility` is misspelt in the dataset. Rename it to `affordability` if you control the data.

## How to Run

1. Click the **Open In Colab** badge above.
2. Upload `insurance_data.csv` to the Colab session (Files panel on the left).
3. Run the cells from top to bottom.

To run locally instead:

```bash
pip install pandas numpy tensorflow scikit-learn matplotlib jupyter
jupyter notebook project.ipynb
```

## Repository Structure

```
insurance_DL/
├── project.ipynb        # Main notebook
├── insurance_data.csv   # Dataset (add this to the repo)
└── README.md
```

## Author

**Atharva Belkhode**
GitHub: [@atharvabelkhode-bit](https://github.com/atharvabelkhode-bit)
