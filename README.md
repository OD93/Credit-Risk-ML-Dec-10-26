# Credit Risk Modelling & Machine Learning

**Project:** Credit Risk Analytics and Probability of Default Modelling  
**Project Date:** December 10, 2026  
**Author:** OD93  
**Domain:** Credit Risk | Machine Learning | Financial Risk Management

---

## 1. Project Overview

This project develops an end-to-end Credit Risk Modelling framework using Python, statistical techniques and machine learning algorithms to assess customer creditworthiness and estimate the Probability of Default (PD).

The project follows a structured credit risk modelling lifecycle, beginning with data understanding and exploratory data analysis (EDA), followed by data preprocessing, feature engineering, Weight of Evidence (WoE), Information Value (IV), model development, hyperparameter optimisation, probability calibration and model validation.

Multiple classification algorithms are explored and evaluated to understand their predictive capabilities and suitability for credit risk applications.

Beyond predictive modelling, the project incorporates Population Stability Index (PSI) for monitoring population and feature stability, and explores the application of credit risk modelling concepts within the IFRS 9 Expected Credit Loss (ECL) framework and Basel regulatory capital calculations.

The overall objective is to demonstrate practical knowledge of credit risk analytics, statistical modelling, machine learning, model validation and regulatory risk measurement.

## 2. Business Objective

The primary objective is to develop a predictive framework that identifies customers with a higher likelihood of defaulting on their credit card obligations.

The modelling exercise focuses on:

- Identifying significant predictors of credit default.
- Understanding relationships between customer financial characteristics and default behaviour.
- Developing interpretable Probability of Default models.
- Comparing traditional statistical models with machine learning algorithms.
- Evaluating model discrimination, classification performance and predictive stability.
- Assessing probability calibration and classification thresholds.
- Understanding model monitoring and validation requirements.
- Exploring the application of PD, LGD and EAD within IFRS 9 and Basel frameworks.

**Business Application:** The resulting analytical framework can support credit underwriting, customer risk segmentation, portfolio monitoring, early risk identification and credit risk measurement.

## 3. Dataset Description

The project uses two CSV files containing customer-level credit information.

### 3.1 Training Dataset – `train.csv`

The training dataset contains 45,528 customer records and 19 columns, including the target variable.

It contains demographic, employment, income, financial obligation and credit history information.

Key variables include:

| Variable | Description |
|---|---|
| customer_id | Unique customer identifier |
| age | Customer age |
| gender | Customer gender |
| owns_car | Car ownership indicator |
| owns_house | Home ownership indicator |
| no_of_children | Number of children |
| net_yearly_income | Annual net income |
| no_of_days_employed | Employment duration |
| occupation_type | Customer occupation |
| total_family_members | Total family members |
| migrant_worker | Migrant worker indicator |
| yearly_debt_payments | Annual debt obligations |
| credit_limit | Assigned credit limit |
| credit_limit_used(%) | Credit utilisation percentage |
| credit_score | Customer credit score |
| prev_defaults | Previous default history |
| default_in_last_6months | Recent default indicator |
| credit_card_default | Target variable |

**Target Variable:** `credit_card_default`

- `0` – Non-Default
- `1` – Default

The observed default rate in the training dataset is approximately 8.12%, indicating an imbalanced classification problem.

### 3.2 Testing Dataset – `test.csv`

The testing dataset contains customer-level predictor information without the target variable.

It is used to generate final predictions after model selection and validation.

The testing dataset is kept separate from model development to avoid using unseen observations during training and validation.

## 4. Project Workflow

The project follows the following analytical sequence:

1. Data Understanding and Exploratory Data Analysis.
2. Data Preprocessing and Feature Engineering.
3. Weight of Evidence, Information Value and PD Modelling.
4. Model Development, Comparison, Tuning and Calibration.
5. Population Stability Index and Population Monitoring.
6. Model Validation and Documentation.
7. IFRS 9 Staging and Significant Increase in Credit Risk.
8. Expected Credit Loss Modelling.
9. Basel Risk-Weighted Assets and Regulatory Capital.

---

# 5. Detailed Notebook Analysis

## Notebook 01 – Data Understanding & Exploratory Data Analysis

**Objective:** Understand the structure, quality, distribution and characteristics of the customer credit dataset before developing predictive models.

### Key Activities

- Imported and inspected the training and testing datasets.
- Examined dataset dimensions, data types and column structures.
- Analysed missing values and duplicate observations.
- Performed descriptive statistical analysis.
- Examined numerical and categorical variable distributions.
- Investigated outliers and unusual observations.
- Analysed the target variable distribution and default rate.
- Examined correlations between numerical predictors.
- Evaluated relationships between customer characteristics and default behaviour.

### Analytical Focus

Particular attention was given to credit-related variables such as:

- Credit utilisation.
- Credit score.
- Previous defaults.
- Recent default history.
- Annual income.
- Employment duration.
- Yearly debt payments.

The analysis identified an approximately 8.12% default rate, highlighting the need to consider class imbalance during model development.

### Outcome

Established an understanding of the dataset, identified data quality issues and evaluated the predictive relevance of available customer characteristics.

## Notebook 02 – Data Preprocessing & Feature Engineering

**Objective:** Transform raw customer information into a consistent, model-ready dataset.

### Key Activities

- Identified and handled missing observations.
- Applied appropriate numerical imputation techniques.
- Used mode-based imputation for categorical variables.
- Examined numerical feature distributions before transformation.
- Encoded categorical variables using One-Hot Encoding.
- Separated independent variables and the target variable.
- Performed stratified training and validation splitting.
- Applied feature scaling where required.
- Ensured consistency between training and validation feature structures.

### Data Preparation

The training dataset was divided into:

| Dataset | Observations |
|---|---:|
| Training | 36,422 |
| Validation | 9,106 |

The split preserved the approximate default distribution.

Following categorical encoding, the model-ready datasets contained 34 features.

Missing values were addressed, and the training and validation feature structures were aligned.

### Outcome

Prepared consistent datasets for statistical modelling and machine learning, while maintaining separation between training and validation observations.

## Notebook 03 – Weight of Evidence, Information Value & PD Modelling

**Objective:** Apply traditional credit risk modelling techniques using WoE, IV and Logistic Regression.

### Key Activities

- Performed numerical feature binning.
- Applied Weight of Evidence transformation.
- Calculated Information Value for predictor assessment.
- Consolidated WoE and IV analysis across features.
- Examined the predictive strength of individual variables.
- Developed Logistic Regression models.
- Evaluated model coefficients and their relationship with default risk.
- Compared full-feature and reduced-feature model specifications.

### Weight of Evidence (WoE)

WoE transforms predictor categories into numerical values based on the relative distribution of non-default and default observations.

It supports interpretable modelling and helps establish relationships between customer characteristics and default likelihood.

### Information Value (IV)

IV evaluates the predictive strength of individual variables based on their ability to distinguish between default and non-default populations.

### Logistic Regression

Logistic Regression was used as the primary statistical modelling approach for estimating Probability of Default.

Two model specifications were evaluated:

- **Model A:** Full feature specification.
- **Model B:** Reduced feature specification, excluding credit score and credit utilisation.

### Outcome

Established the statistical PD modelling foundation using WoE, IV and Logistic Regression, providing an interpretable baseline for subsequent model comparison and optimisation.

## Notebook 04 – Model Development, Tuning & Probability Calibration

**Objective:** Improve model performance through algorithm comparison, hyperparameter optimisation and probability calibration.

### Key Activities

- Developed and compared classification algorithms.
- Evaluated Logistic Regression specifications.
- Explored Decision Trees and ensemble-based methods.
- Examined Random Forest and XGBoost.
- Evaluated K-Nearest Neighbours (KNN).
- Applied cross-validation.
- Performed hyperparameter optimisation.
- Examined regularisation and class weighting.
- Evaluated classification thresholds.
- Compared probability calibration techniques.

### Hyperparameter Tuning

GridSearchCV with StratifiedKFold cross-validation was used to optimise Logistic Regression.

The regularisation parameter C was evaluated across:

`[0.01, 0.1, 1, 10, 100]`

The selected parameter was:

- Best C: 0.01
- Cross-validation ROC-AUC: 0.9929

### Class Weighting

Compared standard Logistic Regression with class-weight-balanced Logistic Regression to understand the impact of class imbalance on default identification.

The balanced specification improved default detection but introduced additional false positives.

### Probability Calibration

Compared two probability calibration approaches:

- Sigmoid Calibration.
- Isotonic Calibration.

| Calibration Method | Brier Score |
|---|---:|
| Sigmoid | 0.01488 |
| Isotonic | 0.01468 |

The Isotonic approach achieved a marginally lower Brier Score in the validation comparison.

### Outcome

Established a structured model optimisation and calibration process, examining the trade-offs between discrimination, default identification and probability reliability.

## Notebook 05 – Population Stability Index (PSI)

**Objective:** Evaluate population stability and identify potential changes in customer characteristics over time.

### Key Activities

- Established reference and comparison populations.
- Examined changes in feature distributions.
- Applied binning to numerical and categorical variables.
- Calculated Population Stability Index.
- Evaluated population distribution shifts.
- Identified potentially unstable characteristics.
- Interpreted PSI results in the context of credit risk monitoring.

### Population Stability Index

PSI measures the extent to which a population distribution changes between two observation periods.

\[
PSI = \sum_i (Actual_i - Expected_i)
\ln\left(\frac{Actual_i}{Expected_i}\right)
\]

Where:

- Expected represents the reference population distribution.
- Actual represents the comparison population distribution.

PSI can support ongoing model monitoring by identifying changes in the underlying population.

### Outcome

Established a framework for monitoring changes in customer populations and identifying potential population drift that may require further investigation.

## Notebook 06 – Model Validation & Documentation

**Objective:** Assess model performance, predictive capability, stability and suitability through a structured validation framework.

### Key Activities

- Evaluated overall classification performance.
- Examined confusion matrices.
- Calculated accuracy, precision, recall and F1-score.
- Evaluated ROC-AUC and Gini.
- Analysed the Kolmogorov-Smirnov statistic.
- Reviewed default identification performance.
- Examined threshold sensitivity.
- Assessed probability calibration.
- Reviewed model stability and PSI results.
- Documented modelling assumptions, limitations and validation observations.

### Model Evaluation Metrics

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Proportion of predicted defaults that are actual defaults |
| Recall | Proportion of actual defaults correctly identified |
| F1-Score | Balance between precision and recall |
| ROC-AUC | Ability to distinguish default and non-default customers |
| Gini | Measure of discriminatory power |
| KS | Separation between default and non-default score distributions |
| Brier Score | Accuracy of predicted probabilities |
| PSI | Population distribution stability |

### Outcome

Established a model validation and documentation framework covering discrimination, classification performance, calibration and population stability.

## Notebook 07 – IFRS 9 Staging & Significant Increase in Credit Risk

**Objective:** Understand the IFRS 9 impairment framework and the classification of financial assets into credit risk stages.

### Key Activities

- Examined the IFRS 9 expected credit loss framework.
- Reviewed the three-stage impairment approach.
- Explored Significant Increase in Credit Risk (SICR).
- Examined the relationship between initial recognition and reporting-date credit risk.
- Reviewed the distinction between 12-month and lifetime ECL.
- Considered the role of forward-looking economic information.

### IFRS 9 Staging Framework

| Stage | Credit Risk Classification | ECL Measurement |
|---|---|---|
| Stage 1 | Performing assets without SICR | 12-month ECL |
| Stage 2 | Significant increase in credit risk | Lifetime ECL |
| Stage 3 | Credit-impaired assets | Lifetime ECL |

### Outcome

Established an understanding of IFRS 9 staging and the relationship between credit risk deterioration and impairment measurement.

## Notebook 08 – Expected Credit Loss (ECL) Modelling

**Objective:** Explore the calculation and interpretation of Expected Credit Loss under IFRS 9.

### Key Activities

- Examined Probability of Default (PD).
- Reviewed Loss Given Default (LGD).
- Examined Exposure at Default (EAD).
- Explored the relationship between the three credit risk parameters.
- Reviewed 12-month and lifetime ECL concepts.
- Considered discounting and the time value of money.
- Examined the role of forward-looking economic scenarios.

### Core ECL Framework

\[
ECL = PD \times LGD \times EAD
\]

This simplified expression illustrates the relationship between the principal credit risk parameters.

In practical IFRS 9 implementation, ECL requires appropriate consideration of marginal default probabilities, exposure profiles, discounting, contractual cash shortfalls and probability-weighted forward-looking scenarios.

### Outcome

Established the conceptual and analytical framework for understanding expected credit losses and the application of PD, LGD and EAD in impairment measurement.

## Notebook 09 – Basel RWA & Regulatory Capital

**Objective:** Explore the Basel credit risk framework and the calculation of Risk-Weighted Assets.

### Key Activities

- Reviewed Basel credit risk capital requirements.
- Examined the concept of Risk-Weighted Assets.
- Explored the Standardised Approach to credit risk.
- Reviewed risk weights and exposure classification.
- Examined the relationship between exposure, risk weights and capital requirements.
- Considered the role of PD, LGD and EAD in the Internal Ratings-Based approach.
- Reviewed the relationship between RWA and regulatory capital.

### Risk-Weighted Assets

Under the Standardised Approach, credit exposures are assigned prescribed risk weights according to their regulatory classification.

A simplified illustration is:

\[
RWA = Exposure \times Risk\ Weight
\]

The applicable capital requirements depend on the relevant regulatory framework, exposure classification and applicable capital ratios.

### Outcome

Established an understanding of the relationship between credit risk measurement, risk-weighted assets and regulatory capital adequacy.

---

# 6. Machine Learning Models

The project explores traditional statistical modelling and machine learning classification techniques.

| Model | Modelling Approach |
|---|---|
| Logistic Regression | Statistical probability-based classification |
| Decision Tree | Rule-based classification |
| Random Forest | Ensemble of decision trees |
| XGBoost | Gradient boosting |
| K-Nearest Neighbours | Distance-based classification |

Logistic Regression provides an interpretable statistical baseline, while tree-based and distance-based algorithms offer alternative approaches to identifying default patterns.

The models are assessed using consistent validation data and relevant classification and discrimination metrics.

# 7. Model Performance & Evaluation

Model evaluation focuses on both classification performance and probability-based risk assessment.

### Baseline Logistic Regression Results

The following results were obtained from the validation comparison of the two baseline model specifications.

| Metric | Model A | Model B |
|---|---:|---:|
| Accuracy | 97.90% | 97.73% |
| Precision | 94.77% | 100.00% |
| Recall | 78.48% | 71.99% |
| ROC-AUC | 0.9936 | 0.8822 |
| KS | 0.9157 | 0.7212 |

Model A demonstrated stronger discrimination and higher default recall, while Model B achieved higher precision.

### Threshold Optimisation

Classification thresholds were also examined to understand the trade-off between identifying default customers and avoiding false positives.

| Metric | Model A | Model B |
|---|---:|---:|
| Accuracy | 98.10% | 97.74% |
| Precision | 99.65% | 100.00% |
| Recall | 76.86% | 72.13% |

The results demonstrate why credit risk model assessment should not rely on accuracy alone, particularly when the default population represents a relatively small proportion of the dataset.

*Note: These are historical baseline and threshold-optimisation results, not necessarily the final selected model's performance.*

# 8. Model Monitoring & Validation

Model monitoring and validation are important components of the credit risk modelling lifecycle.

The project incorporates the following analytical dimensions:

- **Discrimination:** ROC-AUC, Gini and KS.
- **Classification Performance:** Accuracy, precision, recall and F1-score.
- **Probability Reliability:** Brier Score and calibration assessment.
- **Population Stability:** PSI-based distribution monitoring.
- **Model Documentation:** Assumptions, limitations and validation observations.

These techniques provide a foundation for understanding model performance and identifying areas requiring further investigation.

# 9. IFRS 9 & Expected Credit Loss

The project extends the PD modelling foundation into the IFRS 9 impairment framework.

The key concepts explored include:

- Three-stage impairment classification.
- Significant Increase in Credit Risk.
- 12-month Expected Credit Loss.
- Lifetime Expected Credit Loss.
- Probability of Default.
- Loss Given Default.
- Exposure at Default.
- Forward-looking economic scenarios.
- Discounting and probability-weighted ECL.

The objective is to understand how customer-level credit risk estimates contribute to portfolio-level impairment measurement.

# 10. Basel Regulatory Capital

The Basel section explores the regulatory treatment of credit risk and the relationship between credit exposures and capital requirements.

Key concepts include:

- Credit risk exposure classification.
- Standardised Approach.
- Risk-Weighted Assets.
- Risk weights.
- Internal Ratings-Based approach.
- PD, LGD and EAD.
- Regulatory capital adequacy.

This section provides a conceptual connection between predictive credit risk modelling and prudential capital measurement.

# 11. Technology Stack

| Category | Tools & Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | VS Code, Jupyter Notebook |
| Data Manipulation | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Statistical Analysis | SciPy, Statsmodels |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost |
| Model Optimisation | GridSearchCV, Cross-Validation |
| Model Interpretation | WoE, IV, Feature Analysis |
| Model Persistence | Joblib |
| Documentation | Markdown, GitHub |

# 12. Key Skills Demonstrated

**Credit Risk Modelling**
- Probability of Default.
- WoE and IV.
- Credit Risk Scorecard Methodology.
- Logistic Regression.
- Credit Risk Segmentation.

**Machine Learning**
- Supervised Learning.
- Classification Algorithms.
- Feature Engineering.
- Hyperparameter Tuning.
- Cross-Validation.
- Probability Calibration.
- Model Evaluation.

**Model Risk & Monitoring**
- Model Validation.
- Population Stability Index.
- Discrimination and Calibration.
- Model Documentation.

**Regulatory Risk**
- IFRS 9.
- SICR.
- Expected Credit Loss.
- PD, LGD and EAD.
- Basel Framework.
- Risk-Weighted Assets.

# 13. Project Limitations

The project is an educational and analytical implementation based on the available dataset.

The following considerations apply:

- The dataset represents a specific customer population and may not generalise to other lending portfolios.
- Model performance on validation data does not guarantee equivalent performance in production.
- Historical default behaviour may not fully represent future economic conditions.
- Probability calibration and population stability require continued monitoring.
- IFRS 9 implementation requires institution-specific policies, contractual cash flows and forward-looking economic assumptions.
- Basel capital calculations require complete regulatory exposure information and applicable regulatory rules.
- The PD modelling foundation should not be confused with a fully implemented operational credit scoring system with points-to-double-odds scaling and a defined score range.

# 14. Conclusion

This project demonstrates an end-to-end analytical approach to credit risk modelling, combining traditional statistical techniques with machine learning methodologies.

Beginning with customer-level data exploration and preprocessing, the project progresses through WoE/IV analysis, Logistic Regression, machine learning model development, optimisation, probability calibration and model validation.

It further explores population stability monitoring and the application of credit risk parameters within IFRS 9 impairment and Basel regulatory capital frameworks.

The project brings together practical Python programming, statistical analysis, predictive modelling and financial risk concepts to demonstrate the broader application of data science within credit risk management.

---

**Author:** Krishna K. Jena / OD93  
**Project:** Credit Risk Modelling & Machine Learning  
**Date:** December 10, 2026
