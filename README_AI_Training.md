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
Feature engineering was performed to prepare the loan portfolio dataset for machine learning modelling. 
The objective was to improve data quality, ensure compatibility with machine learning algorithms, 
and create a reproducible preprocessing pipeline.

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

The initial Logistic Regression model achieved high accuracy (92.1%) and strong precision (70.7%), indicating that when the model predicted a loan would default, it was often correct. However, recall was only 6.3%, meaning that the model failed to identify most defaulted loans. This indicated that the dataset was imbalanced and that accuracy alone was not a reliable measure of model performance for this problem. To address this issue, a class-weighted Logistic Regression model was developed.


### Balanced Logistic Regression

To address class imbalance, the class_weight='balanced' parameter was applied to the Logistic Regression model, giving greater importance to defaulted loans during training.
This increased recall from 6.3% to 71.8% and improved the F1 Score from 0.116 to 0.421, enabling the model to identify significantly more defaulted loans. Although accuracy decreased, the balanced model was more effective at detecting high-risk borrowers.
A similar balancing approach was also tested in XGBoost using the scale_pos_weight parameter.

### Random Forest

Random Forest was selected because it can capture complex patterns and relationships within the data. The model achieved the highest accuracy (92.2%) while maintaining a good balance between precision and recall.
Feature importance analysis showed that Coupon Rate, Credit Score, EAD, Interest Coverage, Debt-to-Equity Ratio, Leverage, and Initial Rating were the most important predictors of loan default. Overall, Random Forest provided strong predictive performance and useful insights into the factors influencing default risk.

### XGBoost

XGBoost was selected because gradient boosting methods frequently achieve state-of-the-art performance on structured tabular datasets.

The standard XGBoost model achieved the highest F1 Score (0.449), indicating the strongest balance between precision and recall among the models evaluated. A class-balanced version of XGBoost was also tested to improve minority class detection. This increased recall but reduced overall precision and accuracy.

The results demonstrated the trade-off between identifying more defaults and generating additional false positives.

### Neural Network

A Multi-Layer Perceptron (MLP) Neural Network was developed to evaluate a deep learning approach to the problem.

The model achieved competitive results with an F1 Score of 0.415 and a ROC-AUC of 0.856. Training loss decreased consistently throughout training, indicating successful learning and model convergence.

Although the Neural Network performed reasonably well, it did not outperform the best tree-based models on this structured credit-risk dataset.

### Model Comparison

Each evaluation metric provided different insights into model performance.

- **Accuracy** measured overall prediction correctness.
- **Precision** evaluated how reliable default predictions were.
- **Recall** measured the model’s ability to identify actual defaults.
- **F1 Score** balanced precision and recall.
- **ROC-AUC** evaluated the ability to separate risky borrowers from low-risk borrowers.

No single model performed best across all metrics. Logistic Regression achieved the highest ROC-AUC, Random Forest achieved the highest accuracy, Balanced Logistic Regression achieved the highest recall, and XGBoost achieved the highest F1 Score.

These results demonstrate the importance of evaluating multiple metrics rather than relying solely on accuracy.

### Current Conclusions

The experiments showed that model selection depends on the business objective.

If maximizing detection of defaulted borrowers is the primary goal, the class-balanced Logistic Regression model currently provides the strongest recall performance. If a balance between precision and recall is preferred, XGBoost currently produces the highest F1 Score. Random Forest offers strong overall predictive performance and interpretability.

At this stage, Balanced Logistic Regression, Random Forest, and XGBoost remain the strongest candidate models for final selection.

### Remaining Work

The current experiments establish baseline performance and provide an initial comparison of model architectures. Additional work is planned to further improve and validate model performance:

- Hyperparameter optimisation of Random Forest and XGBoost.
- GPU-based Neural Network training and comparison with CPU execution.
- Final model selection based on tuned model performance.
- Evaluation on the held-out test dataset.
- Detailed error analysis using confusion matrices and misclassified examples.
- Creation of a model card documenting the final selected model.

These steps will support a more robust model selection process and provide additional evidence for the final project conclusions.

# MLOps and Experiment Tracking

## Experiment Tracking with MLflow

MLflow was used as the experiment tracking framework to record and compare machine learning experiments throughout the project. The objective was to improve experiment management, support reproducibility, and enable systematic comparison of candidate models.

A local MLflow tracking store was configured during experimentation. Each model evaluation was recorded as a separate experiment run, allowing performance metrics and configuration settings to be stored in a structured format.

## Information Tracked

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

## Experiments Recorded

The following experiments were tracked:

| Experiment |
| --- |
| Logistic Regression |
| Logistic Regression (Balanced) |
| Random Forest |
| XGBoost |
| XGBoost (Balanced) |
| Neural Network |

Each run generated a record containing the model configuration and associated evaluation metrics, enabling direct comparison between alternative approaches.

## Benefits of MLflow

MLflow provided several benefits during model development:

- Centralised recording of experiment results.
- Consistent comparison of multiple models.
- Reproducible documentation of model configurations.
- Simplified identification of high\-performing models.
- Support for future hyperparameter tuning and model version management.

Without experiment tracking, comparing multiple models and configurations can become difficult and error\-prone. MLflow provided a structured approach for managing results and maintaining a history of modelling decisions.

## Current Findings

The experiment history revealed that different models performed best on different evaluation metrics. Logistic Regression achieved the highest ROC\-AUC, Balanced Logistic Regression achieved the highest recall, Random Forest achieved the highest accuracy, and XGBoost achieved the highest F1 Score. These findings informed the selection of candidate models for further tuning and evaluation.

## Future Extensions

The current use of MLflow focused on experiment tracking and metric logging. Future work will extend the implementation by:

- Recording hyperparameter optimisation runs.
- Logging trained model artifacts.
- Tracking computational resource usage.
- Supporting model versioning and model registry functionality.
- Integrating deployment and monitoring workflows.

These enhancements will provide a more complete MLOps pipeline and support the transition from experimentation to production deployment.


## Compute Architecture Selection

Model training and experimentation were primarily conducted using CPU-based resources. Given the dataset size of approximately 50,000 loan records and the complexity of the selected models, including Logistic Regression, Random Forest, XGBoost, and a Neural Network, CPU execution provided sufficient performance while maintaining a simple and cost-effective training environment. Logistic Regression, Random Forest, and XGBoost trained efficiently on CPU resources, and the Neural Network also demonstrated successful learning with a consistently decreasing training loss, indicating model convergence. To further evaluate computational efficiency, GPU-based execution is being considered for the Neural Network to compare training time and predictive performance against the CPU implementation. Although CPU resources were appropriate for the current workload, GPU acceleration and High Performance Computing (HPC) architectures remain potential options for future large-scale datasets, more complex neural network architectures, and extensive hyperparameter tuning experiments.

# Reproducibility

Reproducibility was a key consideration throughout the project. To ensure that experimental results could be recreated consistently, the dataset was processed through a structured pipeline consisting of train, development, and test dataset creation, skewness correction, feature encoding, feature scaling, and model training.

Intermediate datasets were saved after each major preprocessing stage using the Parquet file format and stored in Google Cloud Storage (GCS). Separate versions were maintained for the training, development, and test datasets, allowing experiments to be reproduced without repeating the full preprocessing workflow.

Machine learning experiments were executed using fixed random seeds where supported, ensuring consistent model training and evaluation results across multiple runs. Model configurations, parameters, and evaluation metrics were also recorded using MLflow to support experiment tracking and comparison.

The project workflow, preprocessing steps, feature engineering decisions, and model configurations were documented to enable another student to reproduce the main experimental results using the same dataset and execution environment.


# Hyperparameter Optimisation

Hyperparameter optimisation was performed to improve model performance and identify configurations that provide the best balance between Accuracy, Precision, Recall, F1 Score, and ROC-AUC. All model comparisons and parameter selection activities were conducted using the development dataset, while the test dataset was reserved for final evaluation to prevent test-set leakage.

Initial hyperparameter experiments were conducted to address class imbalance within the dataset. For Logistic Regression, the `class_weight='balanced'` parameter was evaluated and resulted in a substantial improvement in recall compared to the standard model. Similarly, XGBoost experiments investigated the use of the `scale_pos_weight` parameter to increase the importance of the minority default class.

Based on the baseline results, Random Forest and XGBoost were identified as the primary candidates for further optimisation due to their strong predictive performance. Planned tuning activities will focus on parameters that control model complexity, generalisation capability, and class prediction behaviour.

### Planned Random Forest Parameters

| Parameter | Candidate Values |
|------------|------------------|
| n_estimators | 100, 200, 300 |
| max_depth | 5, 10, 20 |
| min_samples_split | 2, 5, 10 |
| min_samples_leaf | 1, 2, 4 |

### Planned XGBoost Parameters

| Parameter | Candidate Values |
|------------|------------------|
| n_estimators | 100, 200, 300 |
| max_depth | 3, 5, 7 |
| learning_rate | 0.01, 0.05, 0.1 |
| scale_pos_weight | Based on class distribution |

A random search or grid search strategy will be used to evaluate combinations of these parameters on the development dataset. The resulting configurations will be compared using multiple evaluation metrics, with particular emphasis placed on Recall, F1 Score, and ROC-AUC due to the credit-risk nature of the problem and the importance of identifying defaulted borrowers.

The best-performing hyperparameter configurations will be selected for final evaluation on the held-out test dataset.

# Error Analysis and Model Weaknesses

Model performance was evaluated using Accuracy, Precision, Recall, F1 Score, and ROC-AUC. While the class-balanced Logistic Regression model achieved the highest recall among the evaluated models, classification errors were still present.

The model produced both false positives and false negatives. False positives occur when a non-defaulted loan is incorrectly classified as a default, while false negatives occur when a defaulted loan is classified as non-default. In a credit-risk context, false negatives are generally considered the more costly error because they may result in lending to borrowers who subsequently default.

The introduction of class balancing significantly increased recall, enabling the model to identify a much larger proportion of defaulted loans. However, this improvement came at the cost of reduced precision, resulting in a higher number of false positive predictions. This trade-off highlights the challenge of balancing risk detection against unnecessary borrower rejection.

The results also showed that different algorithms prioritised different aspects of performance. Logistic Regression produced the strongest ROC-AUC score, Random Forest achieved the highest overall accuracy, and XGBoost produced the highest F1 Score. These findings demonstrate that no single model performed best across all evaluation metrics.

Potential improvements include additional feature engineering, hyperparameter optimisation, threshold tuning, and the incorporation of additional borrower or macroeconomic variables. Future work will also evaluate tuned models on the held-out test dataset and perform a more detailed investigation of misclassified cases.

# Model Card

## Model Name

Balanced Logistic Regression

## Purpose

The model is designed to predict the probability of loan default and support credit-risk assessment within a loan portfolio. The objective is to identify borrowers that are more likely to default and assist with risk management decisions.

## Model Type

Supervised Binary Classification

## Input Features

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

## Target Variable

**defaulted**

- 0 = Non-Default
- 1 = Default

## Training Data

The model was trained using the loan portfolio dataset covering loans issued between 2015 and 2023. A time-based train, development, and test split was used to reduce the risk of data leakage and better simulate real-world forecasting conditions.

## Evaluation Metrics

| Metric | Value |
|----------|----------:|
| Accuracy | 0.8375 |
| Precision | 0.2974 |
| Recall | 0.7177 |
| F1 Score | 0.4205 |
| ROC-AUC | 0.8696 |

## Strengths

- Strong ability to identify defaulted loans.
- Simple and interpretable model structure.
- Competitive ROC-AUC performance.
- Effective baseline for credit-risk modelling.

## Limitations

- Generates a larger number of false positives compared to the standard Logistic Regression model.
- Performance is influenced by class imbalance.
- Trained on a synthetic dataset and may not fully reflect real-world lending behaviour.
- Additional tuning and feature engineering may further improve performance.

## Intended Use

The model is intended for educational purposes and credit-risk assessment experiments. Predictions should be used as a decision-support input rather than as a standalone lending decision tool.

## Future Improvements

- Hyperparameter optimisation.
- Evaluation on the reserved test dataset.
- Additional feature engineering.
- Comparison against tuned Random Forest and XGBoost models.
- Investigation of alternative classification thresholds.
