# Data Handling and Infrastructure

## Milestone 3 - AI Training

For this Milestone, we will develop and compare models that will be best suited for our credit risk modelling project. In order to achieve that the below steps were followed:

1) Data Split into Train, dev and test data

2) Feature Engineering

3) AI training - Model selection and Comparison

4) MLflow - To track model performance

## Data Split

The dataset covers loans originated between 2015 and 2023. To simulate a realistic prediction scenario and avoid data leakage, a time-based splitting strategy was adopted rather than a random split. This approach ensures that models are trained on historical loans and evaluated on more recent observations, reflecting how predictive models would operate in a real-world lending environment.
The dataset was divided into three subsets:

- Training Set: Used for model training and parameter estimation.
- Development Set: Used for model comparison, hyperparameter selection, and experimentation.
- Test Set: Reserved for final model evaluation and not used during model development.
  
Using a dedicated development set allowed multiple models and configurations to be evaluated without introducing test-set leakage.
Dataset Sizes
Dataset	Number of Records

Training - 33359

Development - 5564

Test - 11077

Total - 50000

```
## Training Set (2015-2020)
train_df = loan_df[
    loan_df['origination_date'].dt.year <= 2020
]
train_df = train_df.reset_index(
    drop=True
)

## Validation (2021)
dev_df = loan_df[
    loan_df['origination_date'].dt.year == 2021
]
dev_df = dev_df.reset_index(
    drop=True
)

## Test (2022-2023)
test_df = loan_df[
    loan_df['origination_date'].dt.year >= 2022
]
test_df = test_df.reset_index(
    drop=True
)
```

Target Variable Distribution
The target variable defaulted was examined after splitting to ensure that both classes were represented in each dataset.
Training Set

Non-Default (0) -	27,731
Default (1)	- 5,628

This corresponds to approximately:

- Non-Default: 83.1%
  
- Default: 16.9%
  
The dataset therefore exhibits class imbalance, with substantially fewer defaulted loans than non-defaulted loans.


## Feature Engineering and Data Preparation
Feature engineering was performed to prepare the loan portfolio dataset for machine learning modelling. The objective was to improve data quality, ensure compatibility with machine learning algorithms, create a reproducible preprocessing pipeline, and minimise the risk of data leakage. To prevent data leakage, preprocessing transformations were fitted on the training dataset and then applied to the development and test datasets without using any information from future observations.

### Skewness Correction
Exploratory Data Analysis identified significant positive skewness in several numerical variables, particularly Exposure at 
Default (EAD), Interest Coverage, and Debt-to-Equity Ratio. Highly skewed variables can negatively impact model performance 
by introducing extreme values and uneven feature distributions.
To address this issue, a logarithmic transformation was applied to the identified variables. 
The transformation reduced skewness, compressed extreme values, and produced distributions that were more suitable for 
machine learning algorithms while preserving the underlying relationships within the data.

```
#Transformed skewed variables in Train/dev/test
for col in ['ead', 'interest_coverage', 'debt_to_equity']:
    X_train[col] = np.log1p(X_train[col])

#Skew dev and test data too
for col in ['ead', 'interest_coverage', 'debt_to_equity']:
    X_dev[col] = np.log1p(X_dev[col])

    X_test[col] = np.log1p(X_test[col])
```

### Categorical Feature Encoding
Machine learning algorithms require numerical input features and cannot directly process categorical text values. 
Therefore, categorical variables were encoded before model training. The Initial Credit Rating feature was encoded using 
ordinal encoding because credit ratings possess a natural order representing borrower credit quality. Ratings were mapped 
from the lowest risk category (CCC) to the highest credit quality category (AAA), preserving the ranking information 
contained within the feature. The remaining categorical variables, including Sector, Loan Type, and Collateral Type, were 
transformed using One-Hot Encoding. This created binary indicator variables for each category and prevented the model from 
assuming an artificial ordering between nominal categories.

```
##Ordinal Encoding for initial rating so that its ranked in order
for df in [train_encode_df, dev_encode_df, test_encode_df]:
    df['initial_rating'] = df['initial_rating'].map(
        rating_order
    )
```

```
## One-Hot Encoding for Remaining Cat Features
categorical_cols = [
    'sector',
    'loan_type',
    'collateral'
]

## fit → Training only
## transform → Train, Dev, Test

encoder = OneHotEncoder(
    drop='first',
    handle_unknown='ignore',
    sparse_output=False
)

encoder.fit(
    train_encode_df[categorical_cols]
)

x_train_cat_encoded = encoder.transform(
    train_encode_df[categorical_cols]
)
x_dev_cat_encoded = encoder.transform(
    dev_encode_df[categorical_cols]
)
x_test_cat_encoded = encoder.transform(
    test_encode_df[categorical_cols]
)
```

### Feature Scaling
Numerical variables were standardised using StandardScaler. Feature scaling ensured that variables measured on different 
scales contributed more equally during model training. Standardisation was applied to variables including Maturity Months, 
Credit Score, EAD, Coupon Rate, Leverage, Interest Coverage, and Debt-to-Equity Ratio. Scaling was fitted using only the 
training dataset and subsequently applied to the development and test datasets to prevent data leakage and ensure a 
realistic evaluation process.

```
scale_cols = ['maturity_months', 'credit_score', 'ead',
       'coupon_rate', 'leverage', 'interest_coverage', 'debt_to_equity']

#Create Scaler
scaler = StandardScaler()

#Fit on training Data
scaler.fit(
    train_scale_df[scale_cols]
)

#Transform train, Dev and Test data
train_scale_df[scale_cols] = scaler.transform(
    train_scale_df[scale_cols]
)

dev_scale_df[scale_cols] = scaler.transform(
    dev_scale_df[scale_cols]
)

test_scale_df[scale_cols] = scaler.transform(
    test_scale_df[scale_cols]
)
```

## AI Model Development and Evaluation

### Model Selection Strategy

The objective of this project was to predict loan defaults using historical borrower, loan, and financial information. As of now 4 model types were evaluated and compared.

A range of models were selected to represent different machine learning approaches:

- **Logistic Regression** (linear baseline model)
- **Random Forest** (ensemble tree-based model)
- **XGBoost** (gradient boosting model)
- **Neural Network (Multi-Layer Perceptron)** (deep learning model)

### Baseline Model: Logistic Regression

Logistic Regression was selected as the baseline model because it is widely used in credit-risk modelling and provides a simple, interpretable benchmark.

```
log_reg = LogisticRegression(
    random_state=42,
    max_iter=1000
)
```

The initial Logistic Regression model achieved high accuracy (92.1%) and strong precision (70.7%), indicating that when the model predicted a loan would default, it was often correct. However, recall was only 6.3%, meaning that the model failed to identify most defaulted loans. This indicated that the dataset was imbalanced and that accuracy alone was not a reliable measure of model performance for this problem. To address this issue, a class-weighted Logistic Regression model was developed.


### Balanced Logistic Regression

To address class imbalance, the class_weight='balanced' parameter was applied to the Logistic Regression model, giving greater importance to defaulted loans during training.

```
log_reg_balanced = LogisticRegression(
    class_weight='balanced',
    random_state=42,
    max_iter=1000
)
```

This increased recall from 6.3% to 71.8% and improved the F1 Score from 0.116 to 0.421, enabling the model to identify significantly more defaulted loans. Although accuracy decreased, the balanced model was more effective at detecting high-risk borrowers.
A similar balancing approach was also tested in XGBoost using the scale_pos_weight parameter.

### Random Forest

Random Forest was selected because it can capture complex patterns and relationships within the data. The model achieved the highest accuracy (92.2%) while maintaining a good balance between precision and recall.

```
random_forest = RandomForestClassifier(
    random_state = 42
)
```

Feature importance analysis showed that Coupon Rate, Credit Score, EAD, Interest Coverage, Debt-to-Equity Ratio, Leverage, and Initial Rating were the most important predictors of loan default. Overall, Random Forest provided strong predictive performance and useful insights into the factors influencing default risk.

```
feature_importance = pd.DataFrame({
    'Feature': x_train_models.columns,
    'Importance': random_forest.feature_importances_
})

feature_importance = feature_importance.sort_values(
    'Importance',
    ascending=False
)

feature_importance.head(10)
```

### XGBoost

XGBoost was selected because gradient boosting methods frequently achieve state-of-the-art performance on structured tabular datasets.

```
xgb_model = XGBClassifier(
    random_state=42,
    eval_metric='logloss'
)
```

The standard XGBoost model achieved the highest F1 Score (0.449), indicating the strongest balance between precision and recall among the models evaluated. A class-balanced version of XGBoost was also tested to improve minority class detection. This increased recall but reduced overall precision and accuracy.

```
xgb_balanced = XGBClassifier(
    random_state=42,
    eval_metric='logloss',
    scale_pos_weight=4.93
)
```

The results demonstrated the trade-off between identifying more defaults and generating additional false positives.

### Neural Network

A Multi-Layer Perceptron (MLP) Neural Network was developed to evaluate a deep learning approach to the problem. The model was trained for 50 epochs using the Adam optimizer, a learning rate of 0.001, and a batch size of 128. The Neural Network achieved an F1 Score of 0.415 and a ROC-AUC of 0.856. Training loss decreased consistently throughout the training process, indicating successful learning and model convergence. Although the Neural Network produced competitive results, it did not outperform the best-performing tree-based models on this structured credit-risk dataset.

<img width="700" height="470" alt="image" src="https://github.com/user-attachments/assets/3690518c-17b9-4cf2-b32d-d28938a3ccec" />


### Model Comparison

Each evaluation metric provided different insights into model performance.

- **Accuracy** measured overall prediction correctness.
- **Precision** evaluated how reliable default predictions were.
- **Recall** measured the model’s ability to identify actual defaults.
- **F1 Score** balanced precision and recall.
- **ROC-AUC** evaluated the ability to separate risky borrowers from low-risk borrowers.

No single model performed best across all metrics. Logistic Regression achieved the highest ROC-AUC, Random Forest achieved the highest accuracy, Balanced Logistic Regression achieved the highest recall, and XGBoost achieved the highest F1 Score.

These results demonstrate the importance of evaluating multiple metrics rather than relying solely on accuracy.

### Current Model Conclusions

The experiments showed that model selection depends on the business objective. If maximizing the detection of defaulted borrowers is the primary goal, the class-balanced Logistic Regression model currently provides the strongest recall performance. If a balance between precision and recall is preferred, XGBoost currently produces the highest F1 Score. Random Forest offers strong overall predictive performance and interpretability.

At this stage, Balanced Logistic Regression, Random Forest, and XGBoost remain the strongest candidate models for further optimization. Further hyperparameter tuning will be performed on these models to explore potential performance improvements before selecting the final model for evaluation on the test dataset.

### Hyperparameter Optimisation

Initial hyperparameter optimisation was performed to improve model performance and address class imbalance within the dataset. For Logistic Regression, the `class_weight='balanced'` parameter was introduced, which significantly improved the model's ability to identify defaulted loans. A similar approach was applied to XGBoost using the `scale_pos_weight` parameter to give greater importance to the minority default class.

Based on the baseline results, Random Forest and XGBoost have been selected for further hyperparameter tuning in the next phase of the project. Future experiments will focus on tuning key parameters such as the number of trees, tree depth, learning rate, and class balancing settings to further improve predictive performance. All tuning activities will continue to use the development dataset, while the test dataset will remain reserved for final model evaluation.


# MLOps and Experiment Tracking

## Experiment Tracking with MLflow

MLflow was used as the experiment tracking framework to record and compare models throughout the project. MLflow provided a structured approach for managing results and maintaining a history of modelling decisions. A local MLflow tracking store was configured during experimentation. Each model evaluation was recorded as a separate experiment run, allowing performance metrics and configuration settings to be stored in a structured format.

## Experiment records and Findings

For each experiment, MLflow recorded:

- Model type and architecture
- Class balancing configuration
- Hyperparameter settings where applicable
- Accuracy
- Precision
- Recall
- F1 Score
- ROC\-AUC

For Neural Network experiments, training loss was additionally recorded across epochs to monitor learning progress and convergence behaviour.

```
#Create local tracking store
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

mlflow.set_tracking_uri(
    "file:///content/mlruns"
)

mlflow.set_experiment(
    "Loan_Default_Prediction"
)
```

```
runs = mlflow.search_runs()

runs[[
    'tags.mlflow.runName',
    'metrics.Accuracy',
    'metrics.Precision',
    'metrics.Recall',
    'metrics.F1',
    'metrics.ROC_AUC'
]]
```
<img width="639" height="165" alt="image" src="https://github.com/user-attachments/assets/2113e45c-5053-409b-97b5-adb37d417018" />

The experiment history revealed that different models performed best on different evaluation metrics. Logistic Regression achieved the highest ROC\-AUC, Balanced Logistic Regression achieved the highest recall, Random Forest achieved the highest accuracy, and XGBoost achieved the highest F1 Score. These findings informed the selection of candidate models for further tuning and evaluation.

Additional experiments, including hyperparameter tuning, GPU-based Neural Network training, final model selection, and future model evaluations, will continue to be tracked using MLflow to ensure consistent experiment management and reproducibility throughout the project.


## Compute Architecture Selection

Model training and experimentation were primarily conducted using CPU-based resources. Given the dataset size and model complexity, CPU execution provided sufficient performance for Logistic Regression, Random Forest, XGBoost, and Neural Network training. The Neural Network showed successful learning through a consistently decreasing training loss. To further investigate computational efficiency, GPU-based training is planned for the Neural Network to compare training time and performance against the CPU implementation. 

## Reproducibility

Reproducibility was considered throughout the project to ensure that experiments could be repeated and verified. The dataset followed a structured workflow that included train, development, and test data splitting, skewness correction, feature encoding, feature scaling, and model training.
To support reproducibility, datasets were saved after each major preprocessing stage in Parquet format and stored in Google Cloud Storage (GCS). Separate versions were maintained for the training, development, and test datasets, reducing the need to repeat preprocessing steps.
Fixed random seeds were used where applicable, and MLflow was used to record model configurations, parameters, and evaluation metrics. In addition, preprocessing steps, feature engineering decisions, and model settings were documented to enable the experiments to be reproduced in the same environment.


## Error Analysis and Model Weaknesses

Model performance was evaluated using Accuracy, Precision, Recall, F1 Score, and ROC-AUC. As model development is still ongoing, this section provides observations based on the results obtained so far.
The experiments showed that all models produced both false positives and false negatives. In a credit-risk context, false negatives are generally more serious because they represent defaulted loans that were not identified by the model.
Class balancing significantly improved the recall metrics of Logistic Regression, allowing the model to identify more defaulted loans, but this came at the cost of lower precision and an increase in false positive predictions. This highlights the trade-off between detecting risky borrowers and incorrectly flagging safe borrowers.
The results also showed that different models demonstrated different strengths, indicating that model selection requires balancing multiple performance metrics.


# Model Card

### Model Name

Balanced Logistic Regression

### Purpose

The model is designed to predict the probability of loan default and support credit-risk assessment within a loan portfolio. The objective is to identify borrowers that are more likely to default and assist with risk management decisions.

### Model Type

Supervised Binary Classification

### Input Features

The model was trained using borrower, loan, and financial characteristics, including:

- Maturity Months
- Credit Score
- Exposure at Default (EAD)
- Coupon Rate
- Leverage
- Interest Coverage
- Debt-to-Equity Ratio
- Initial Credit Rating
- Sector
- Loan Type
- Collateral Type

### Target Variable

**defaulted**

- 0 = Non-Default
- 1 = Default

### Training Data

The model was trained using the loan portfolio dataset covering loans issued between 2015 and 2023. A time-based train, development, and test split was used to reduce the risk of data leakage.

### Evaluation Metrics

| Metric | Value |
|----------|----------:|
| Accuracy | 0.8375 |
| Precision | 0.2974 |
| Recall | 0.7177 |
| F1 Score | 0.4205 |
| ROC-AUC | 0.8696 |

### Strengths

- Strong ability to identify defaulted loans.
- Simple and interpretable model structure.
- Competitive ROC-AUC performance.
- Effective baseline for credit-risk modelling.

### Limitations

- Generates a larger number of false positives compared to the standard Logistic Regression model.
- Performance is influenced by class imbalance.
- Trained on a synthetic dataset and may not fully reflect real-world lending behaviour.
- Additional tuning and feature engineering may further improve performance.

### Intended Use

The model is intended for educational purposes and credit-risk assessment experiments. Predictions should be used as a decision-support input rather than as a standalone lending decision tool.

## Future Work

The following activities are planned for the next phase of the project:

- Tune the Random Forest and XGBoost models to improve performance.
- Train the Neural Network using a GPU and compare the results with CPU training.
- Select the best-performing model based on the tuning results.
- Evaluate the final model using the reserved test dataset.
- Perform a more detailed error analysis using confusion matrices and incorrectly classified loans.
- Explore additional feature engineering opportunities.
- Test different prediction thresholds to see if model performance can be improved.

MLflow will continue to be used to:

- Track future experiments and tuning runs.
- Record model parameters and performance metrics.
- Save trained model artifacts.
- Support model versioning and experiment comparison.
- Track resource usage and future deployment-related activities.

These steps will help improve model performance and support the selection of the most suitable model for loan default prediction.

## AI Usage 

AI tools was used to support research, concept clarification, code troubleshooting, and report drafting during this project. All experimental work, model training, evaluation, and final project decisions were completed and verified by the author.
