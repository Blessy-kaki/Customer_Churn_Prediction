# Customer Churn Prediction and Analytics

## Project Overview

Customer Churn Prediction is a Machine Learning project that predicts whether a telecom customer is likely to leave a service provider.

The project uses customer information, service details, contract types, and billing information to identify potential customer churn.

An interactive web application is developed using **Streamlit**, allowing users to explore customer data, visualize churn patterns, and predict churn for individual customers.

## Project Objectives

- Analyze customer data to understand churn behavior.
- Identify important factors associated with customer churn.
- Build and evaluate Machine Learning models.
- Predict whether a customer is likely to leave.
- Provide an interactive dashboard for data visualization and analysis.

## Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Saving:** Joblib
- **Web Application:** Streamlit
- **Development Environment:**  VS Code

## Dataset

The project uses the IBM Telco Customer Churn dataset.

- Original records: 7,043 customers
- Records after data cleaning: 7,032 customers
- Original columns: 21
- Target variable: `Churn`

The dataset contains customer demographics, services, contract information, and billing details.

## Project Workflow

1. **Data Collection:** Load the telecom customer churn dataset.
2. **Data Cleaning:** Handle missing values and convert data types.
3. **Exploratory Data Analysis:** Analyze customer churn patterns using charts and visualizations.
4. **Data Preprocessing:** Separate numerical and categorical features.
5. **Feature Encoding:** Apply One-Hot Encoding to categorical variables.
6. **Feature Scaling:** Apply StandardScaler to numerical features.
7. **Model Building:** Train and compare Logistic Regression and Random Forest models.
8. **Model Evaluation:** Evaluate models using accuracy, precision, recall, and F1-score.
9. **Model Deployment:** Save the trained model and build an interactive Streamlit application.

## Machine Learning Models

The following models were trained and evaluated:

- Logistic Regression
- Random Forest Classifier

The scaled Logistic Regression model was selected as the final model based on its overall evaluation results.

## Model Performance

**Final Model: Scaled Logistic Regression**

| Evaluation Metric |  Score |
| ----------------- | -----: |
| Accuracy          | 80.38% |
| Precision         | 64.85% |
| Recall            | 57.22% |
| F1-Score          | 60.80% |

These results were obtained using the test dataset.

## Streamlit Application Features

### 1. Dashboard

- Displays total customers, churned customers, and retained customers.
- Shows the overall churn rate.
- Visualizes customer churn distribution.
- Analyzes churn based on contract type, payment method, and internet service.
- Displays churn patterns based on customer tenure and monthly charges.
- Provides interactive filters for contract type and internet service.

### 2. Churn Prediction

- Accepts customer information through an interactive form.
- Predicts whether a customer is likely to churn.
- Displays churn and retention probabilities.
- Categorizes predicted churn probability into Low, Medium, and High risk levels.
- Provides suggestions based on customer details.
- Supports CSV report downloads.

### 3. About Project

Provides information about the project, its objectives, technologies, and Machine Learning approach.


### Step 2: Navigate to the project folder

```bash
cd Customer_Churn_Prediction
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the virtual environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Streamlit application

```bash
streamlit run app/app.py
```

The application will open in your browser at:

`http://localhost:8501`

## Key Learnings

- Data cleaning and preprocessing
- Exploratory Data Analysis
- Categorical feature encoding
- Numerical feature scaling
- Logistic Regression and Random Forest
- Model evaluation and comparison
- Saving and loading Machine Learning models
- Building interactive applications using Streamlit

## Future Improvements

- Improve churn detection, especially recall.
- Explore additional Machine Learning models.
- Perform hyperparameter tuning.
- Add more customer behavior insights.
- Improve prediction performance using advanced techniques.

## Disclaimer

This project is developed for educational and portfolio purposes. Model predictions are estimates and should not be treated as guaranteed customer behavior.

---

**Developed as a Machine Learning and Data Science portfolio project.**
