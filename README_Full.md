# Loan Default Prediction: Data Handling and Infrastructure

## Project overview

This project develops a machine learning system to identify loans that may default. It covers data storage, exploration, model training, an inference API, load testing and retraining.

The main goal is to **predict and flag loans at risk of default** so that a credit risk analyst can review them. The system is not intended to approve or reject loans automatically.

The original project also considered economic scenarios and portfolio expected loss. These were not implemented in the final model. They remain possible future extensions.

### Main results

| Item | Result |
|---|---|
| Dataset | 50,000 synthetic loans across 10 sectors |
| Task | Binary classification: `defaulted` = 0 or 1 |
| Final model | XGBoost, Version 1.0.0 |
| Classification threshold | 0.40 |
| Test set | 11,077 loans from 2022–2023 |
| Test ROC-AUC | 0.875 |
| Test average precision (PR-AUC summary) | 0.441 |
| Test recall | 81.8% |
| Test precision | 26.7% |
| Serving | FastAPI with single and batch predictions |

The model detected **708 of 865 defaulted loans** in the test set. It also incorrectly flagged 1,941 loans that did not default. This is an important limitation: the model can help identify loans for review, but its predictions should not be used alone for lending decisions.

## Repository files

| File | Purpose |
|---|---|
| [Project_AI_Infra_Object_storage.ipynb](Project_AI_Infra_Object_storage.ipynb) | Milestone 1: data download and cloud storage |
| [Project_AI_Infra_EDA.ipynb](Project_AI_Infra_EDA.ipynb) | Milestone 2: exploratory analysis and data cleaning |
| [Project_AI_Infra_AI_Training.ipynb](Project_AI_Infra_AI_Training.ipynb) | Milestone 3: model training, tuning and evaluation |
| [Project_AI_Infra_Preprocessing.ipynb](Project_AI_Infra_Preprocessing.ipynb) | Recreates and saves preprocessing for the API |
| [Model_Serving_and_Inference_Service.ipynb](Model_Serving_and_Inference_Service.ipynb) | Milestone 4: inference API, load tests and retraining |
| [requirements.txt](requirements.txt) | Python library versions |

Separate milestone READMEs contain more detailed explanations. The filenames and links above should be checked against the final GitHub repository before submission.

## Project Workflow

The following steps were carried out manually in Google Colab:

1. **Download and store the data.** The original CSV files were downloaded from Kaggle and uploaded to Google Cloud Storage (GCS) without modification.
2. **Explore and clean the loan data.** The dataset was examined for missing values, duplicates, distributions, class imbalance and columns that could cause data leakage.
3. **Create the datasets.** The loans were divided chronologically into training, development and test sets.
4. **Prepare the model inputs.** Log transformations, encoding and scaling were applied. The encoder and scaler were fitted using only the training data.
5. **Train and compare models.** Logistic Regression, Random Forest, XGBoost and a neural network were trained and compared, including class-balanced alternatives.
6. **Tune the shortlisted models.** Twenty XGBoost configurations and twenty Logistic Regression configurations were tested using random search and the development set.
7. **Select and save the model.** XGBoost was selected as the final model, a classification threshold was chosen, and performance was evaluated on the held-out test set. The model and its settings were then saved to GCS.
8. **Prepare the API files.** A separate preprocessing notebook was used to save the encoder, scaler and configuration required by the final model.
9. **Serve and test predictions.** A FastAPI service was developed, prediction consistency was checked, and performance was tested using Locust.
10. **Demonstrate retraining.** Eligible 2021 loans were added to the training data, Version 2 was trained, both versions were compared, and model promotion and rollback were demonstrated.

These steps were completed through Google Colab notebooks rather than a fully automated production pipeline.


## Data source and storage

**Source:** [Credit Risk Dataset: 50K Loans, 10 Sectors](https://www.kaggle.com/datasets/sergionefedov/credit-risk-dataset-50k-loans-10-sectors), published by Sergio Nefedov on Kaggle.

The dataset contains seven CSV files. The main modelling file is `loan_portfolio.csv`, with 50,000 synthetic loan records. The other files were retained for exploration but were not included in the final model training.

The project uses the GCS bucket `credit-risk-raw-data`. The main folders are:

| GCS folder | Contents |
|---|---|
| `raw/` | Original CSV files |
| `processed/` | Cleaned loan data |
| `Split_data/` | Training, development and test Parquet files |
| `Split_data/feature_eng/` | Intermediate and final processed features |
| `preprocessing_steps/v1/` | Fitted encoder, scaler and configuration |
| `selected_model_parameters/` | Selected model settings |
| `final_model/` | Final model, threshold and evaluation artifacts |
| `serving/v1.0.0/` and `serving/v2.0.0/` | Model-serving bundles |
| `mlflow-backups/` and `mlflow/` | Experiment records and registry backup |

### BigQuery

The original CSV files were also loaded into **BigQuery tables so they could be explored using SQL**. BigQuery was useful for storing and inspecting the different tables, but **it was not effectively used in the final modelling workflow**. The final loan dataset was cleaned and processed using Python and Pandas.

**Future extension:** BigQuery could be used to join and analyse the other CSV files, such as scenario or portfolio information, after checking join keys and preventing duplicate loan records. This could support sector analysis, economic scenarios and portfolio expected-loss calculations.

### Data split

| Dataset | Loan years | Records | Purpose |
|---|---|---:|---|
| Training | 2015–2020 | 33,359 | Fit models and preprocessing |
| Development | 2021 | 5,564 | Tune models and select threshold |
| Test | 2022–2023 | 11,077 | Final independent evaluation |

A chronological split was chosen because the model should learn from earlier loans and be evaluated on later ones. The test set was kept out of original model development.

## Milestone 1: Data storage

The seven CSV files were downloaded using `kagglehub`, created a GCS bucket and uploaded the original data. Also the files were loaded into BigQuery for SQL exploration.

The original CSVs were kept unchanged. Processed files were saved as **Parquet** because they are compressed and preserve column types, making them convenient for later analysis and model training.

## Milestone 2: Exploratory analysis and cleaning

The analysis showed:

- **Class imbalance:** 13.9% of loans defaulted. Accuracy alone would therefore be misleading.
- **Potential leakage:** Nine columns, including `default_date`, `recovery_rate` and `lgd`, were removed because they would not be suitable inputs at the time of prediction.
- **Skewed features:** `ead`, `interest_coverage` and `debt_to_equity` were log-transformed in Milestone 3.
- **Credit risk patterns:** Lower credit scores and weaker initial ratings were associated with higher default rates.
- **Data quality:** The retained modelling columns had no reported missing values or duplicate rows.

The cleaned dataset was saved to GCS for model development.

## Milestone 3: Model training and selection

### Preprocessing

The modelling workflow applies:

1. `log1p` to `ead`, `interest_coverage` and `debt_to_equity`.
2. Ordinal encoding for `initial_rating`, from CCC (0) to AAA (6).
3. One-hot encoding for `sector`, `loan_type` and `collateral`.
4. Standard scaling for seven numerical columns.
5. Removal of date columns from the final model inputs.

This produces **23 numerical model features**. The encoder and scaler were fitted using the training loans only, then reused to transform development and test data.

### Models and tuning

An initial comparison was done using six configurations across four model families: Logistic Regression, balanced Logistic Regression, Random Forest, XGBoost, balanced XGBoost and a neural network.

Logistic Regression had the highest baseline ROC-AUC, while XGBoost had the highest baseline F1-score. Both model families were shortlisted and then ran a **20-trial random search for each** using the 2021 development set.

| Best tuned candidate | Development ROC-AUC | Average Precision | Selected threshold | Recall at threshold |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.881 | 0.418 | 0.20 | 71.1% |
| **XGBoost (selected)** | 0.873 | **0.448** | 0.40 | **75.1%** |

XGBoost was selected because it achieved better Average Precision and identified more defaults at the chosen threshold. Logistic Regression remained a strong alternative because it had slightly higher ROC-AUC and was easier to interpret.

**Selected XGBoost settings:** 100 trees, maximum depth 5, learning rate 0.01, subsample 0.8, column sampling 1.0, L2 regularisation 10 and positive-class weight 3.

### Final evaluation and limitations

On the unchanged 2022–2023 test set, XGBoost achieved **81.8% recall, 26.7% precision and 0.875 ROC-AUC**. It missed 157 defaults and incorrectly flagged 1,941 non-defaulted loans.

The error analysis showed that the model relied strongly on initial credit rating. It missed defaults among better-rated loans and flagged many CCC loans that did not default. The scores were also not well calibrated, so they should not be treated as exact default probabilities without further work.

**MLflow** was used to track model experiments, configurations, metrics and artifacts. Experiment records were backed up outside the temporary Colab environment.

## Preprocessing for the API

**Notebook:** [Project_AI_Infra_Preprocessing.ipynb](Project_AI_Infra_Preprocessing.ipynb)

This notebook repeats the Milestone 3 preprocessing in one place. It fits the encoder and scaler **only on the 2015–2020 training loans**, then saves them with the configuration to GCS. This allows the Milestone 4 API to prepare new loans in exactly the same way as the original model.

The saved files are:

- `preprocessing_steps/v1/encoder.joblib`: learned categories for one-hot encoding.
- `preprocessing_steps/v1/scaler.joblib`: fitted scaling statistics.
- `preprocessing_steps/v1/config.json`: transformations, rating mapping and final feature order.

For API predictions, the saved objects are loaded and used with `transform()`. They are **not fitted again for each request**.

**Run order:** after Milestone 2 and Milestone 3 model preparation, but **before Milestone 4**. The notebook uses the original training records and does not include the 2021 development or 2022–2023 test records when fitting the preprocessing objects.

## Milestone 4: Serving, load testing and retraining

### Inference service

The final XGBoost model is served using **FastAPI**. It exposes:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Check service readiness |
| `GET /model` | Show model version and metadata |
| `POST /predict` | Predict one loan |
| `POST /predict/batch` | Predict up to 100 loans |

The API validates the input, applies saved preprocessing and returns the default score, classification, threshold and model version. Invalid requests return HTTP 422. The reported parity check matched Milestone 3 predictions, and 13 automated API tests passed.

### Load testing

Locust was used to send prediction requests at increasing levels of concurrency on a Colab environment with **2 CPU cores and 13.6 GB RAM**. The chosen target was **p95 latency below 100 ms**.

The final no-wait tests showed that the one-worker API handled about 70 requests per second before latency increased sharply. Two workers provided some improvement at high concurrency, but not twice the throughput. Batch requests were much more efficient when many loans were scored together.

These measurements were made in Colab. Longer tests and separate load-generation hardware would be needed for reliable deployment capacity planning.

### Continuous retraining

The 2021 loans (dev set) were used to simulate new labelled data arriving after the original training period:

- **4,180 loans** from January–September 2021 were added to training.
- **1,384 loans** from October–December 2021 were reserved as a decision set.
- The 2022–2023 test set remained unchanged.

The retraining process checks data quality and drift, applies preprocessing, retrains XGBoost with the same settings and evaluates the new version. Version 2 was trained on **37,539 loans**.

| Final test metric | Version 1 | Version 2 |
|---|---:|---:|
| Average Precision | 0.441 | 0.439 |
| ROC-AUC | 0.875 | 0.872 |
| Recall | **81.8%** | 78.7% |
| Precision | 26.7% | **30.7%** |
| Defaults detected | **708** | 681 |
| False positives | 1,941 | **1,537** |

Version 2 produced **404 fewer false alarms**, but missed **27 more actual defaults**. Since identifying defaults was the main priority, Version 1 was retained after the comparison.

Both versions were saved separately and recorded in the MLflow Model Registry. The project demonstrated promotion to Version 2 and rollback to Version 1. **Version 1.0.0 remains the selected model.**

## How to run the project

The project was developed in Google Colab using Google Cloud Storage. The steps below describe the manual notebook workflow rather than a one-command installation.

1. **Prepare access.** Use a Google account with Colab and access to a Google Cloud project and GCS bucket. The original project bucket is private.
2. **Install dependencies.** Use the versions listed in [requirements.txt](requirements.txt), then authenticate to Google Cloud in Colab.
3. **Run Milestone 1.** Download the original CSV files from Kaggle (or provided copies in GCS if the Kaggle source is unavailable), create the bucket and upload the raw files. The BigQuery load is for SQL exploration.
4. **Run Milestone 2.** Explore and clean the loan data and save the processed dataset to GCS.
5. **Run Milestone 3.** Create the chronological splits, train and tune models, select XGBoost and save the final model and threshold.
6. **Run the preprocessing notebook.** Fit the encoder and scaler on the original 2015–2020 training loans and save the objects and configuration to GCS.
7. **Run Milestone 4.** Restore the model bundle, build and test FastAPI, run Locust tests, introduce the additional 2021 training batch, compare versions and demonstrate rollback.

**Important:** The original GCS bucket and project IDs are specific to this project. Another user must configure their own project, bucket, access permissions and file paths. Some notebooks also depend on files created by earlier notebook cells. Follow the documented run order and confirm the expected outputs at each stage.

The API code, tests, Dockerfile and serving bundle are generated by the Milestone 4 notebook. The Dockerfile was prepared but not built or tested in Colab.

## Limitations and future work

- The dataset is synthetic and may not represent real lending behaviour.
- The model has low precision and should support human review rather than automated credit decisions.
- Default scores are not calibrated, so portfolio expected loss should not be calculated directly from them.
- The model depends strongly on initial credit rating and misses some defaults among better-rated loans.
- The additional 2021 records had already been used during earlier development, which limits the independence of later comparisons.
- The final test results influenced the rollback decision, so that test set should not be reused for further model selection.
- Load testing was performed in Colab for short periods. The Docker image and a permanent cloud deployment were not tested.
- **BigQuery extension:** The stored tables could later be joined with other CSVs for sector analysis, economic scenarios and portfolio expected loss, with careful checks to avoid duplicate loans and leakage.
- A future version could automate notebook steps, calibrate probabilities, monitor drift and choose thresholds using actual business costs.

## AI usage

Claude (Anthropic) and Microsoft Copilot were used for explanations, coding support, debugging and documentation assistance. The project workflow, technical decisions, including the selection of the final model, and the accuracy of the code and reported results remain the author's responsibility.
