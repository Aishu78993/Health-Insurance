# Health Insurance Cost Prediction Using Machine Learning

## Project Overview
The Health Insurance Cost Prediction project is a machine learning application that predicts an individual's estimated medical insurance charges based on personal and health-related information.

The project uses a Random Forest Regression algorithm to learn patterns from historical insurance data and estimate insurance costs for new individuals.

A Flask-based web application is also developed to allow users to enter their details and receive a predicted insurance cost.

## Objectives
- Analyze health insurance data.
- Perform data cleaning and preprocessing.
- Identify important factors influencing insurance charges.
- Build a machine learning regression model.
- Evaluate the model using appropriate performance metrics.
- Develop a web application for insurance cost prediction.

## Dataset
The project uses the Medical Cost Personal Dataset (`insurance.csv`).

**Dataset source:**  
https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv

The dataset contains 1,338 records and 7 columns before duplicate removal.

### Dataset Features

| Feature | Description |
|---|---|
| age | Age of the individual |
| sex | Gender |
| bmi | Body Mass Index |
| children | Number of children |
| smoker | Smoking status |
| region | Residential region |
| charges | Medical insurance cost (target variable) |

After removing duplicate records, 1,337 records were used.

## Technologies Used
- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Flask
- HTML

## Project Workflow

### 1. Data Collection
The insurance dataset is loaded using Pandas.

### 2. Data Preprocessing
- Checked for missing values.
- Identified and removed duplicate records.
- Converted categorical variables into numerical values using One-Hot Encoding.

### 3. Model Training
- Selected the input features and target variable.
- Split the dataset into 80% training data and 20% testing data.
- Implemented the Random Forest Regressor.
- Used 200 decision trees for model training.

### 4. Model Evaluation
The trained model was evaluated using:
- **R² Score:** Measures how well the model explains variation in insurance charges.
- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted charges.

### 5. Model Saving
The trained model and feature-column information are saved using Joblib in a file named `model.pkl`.

### 6. Web Application
A Flask web application is developed to accept user inputs, including:
- Age
- BMI
- Number of children
- Sex
- Smoking status
- Region

After submitting the details, the application displays the predicted insurance cost.

## Model Performance

The model achieved the following results on the test dataset:

| Evaluation Metric | Result |
|---|---:|
| R² Score | 0.884 |
| Mean Absolute Error | 2532.47 |

The R² score indicates that the model explains approximately 88.4% of the variation in the test-set insurance charges.

## Feature Importance
The three most influential features reported by the model were:

1. Smoker status (no) – 0.456094
2. BMI – 0.211994
3. Smoker status (yes) – 0.143205

## Project Structure

```text
Health-Insurance/
│
├── Untitled0.ipynb
├── train_model.py
├── app.py
├── insurance.csv
├── model.pkl
└── README.md
```

`model.pkl` is generated when the training script runs successfully.

## How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/Aishu78993/Health-Insurance.git
cd Health-Insurance
```

### Step 2: Install Required Libraries

```bash
pip install pandas scikit-learn joblib flask
```

### Step 3: Train the Model

```bash
python train_model.py
```

This generates the trained model file `model.pkl`.

### Step 4: Run the Flask Application

```bash
python app.py
```

### Step 5: Open the Application

Open the local URL displayed in the terminal:

```text
http://127.0.0.1:5000/
```

Enter the required details and click the Predict button to view the estimated insurance cost.

## Project Outcome
The project demonstrates how machine learning can be used to estimate medical insurance charges from individual information. It combines data preprocessing, regression modelling, model evaluation, and Flask application development into a complete prediction workflow.

## Author
Aishwarya
