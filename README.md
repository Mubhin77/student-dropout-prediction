# 🎓 Student Dropout Prediction Using Machine Learning

An end-to-end machine learning project that predicts whether a higher education student is likely to graduate or drop out using demographic, academic, and socioeconomic information available at the time of admission.

This project demonstrates a complete machine learning workflow, including data preprocessing, exploratory data analysis, statistical analysis, feature selection, model development, experiment tracking, evaluation, and deployment using Streamlit and Docker.

---

## 1. Project Overview

Student dropout is a major challenge for higher education institutions. Identifying students who may be at risk of dropping out can help institutions understand student retention patterns and provide appropriate academic support.

The objective of this project is to develop a machine learning classification system that predicts whether a student will eventually graduate or drop out based on admission-time information.

**Project details**

| Item                        | Description                      |
| --------------------------- | -------------------------------- |
| Domain                      | Education                        |
| Problem type                | Supervised Binary Classification |
| Programming language        | Python                           |
| Final algorithm             | Logistic Regression              |
| Number of selected features | 12                               |
| Experiment tracking         | MLflow                           |
| Application                 | Streamlit                        |
| Containerization            | Docker                           |

**Prediction classes:**

- Graduate (0)
- Dropout (1)

Students with an `Enrolled` outcome were excluded from the binary classification task.

## 2. Dataset

This project uses the **Predict Students' Dropout and Academic Success** dataset from the UCI Machine Learning Repository.

**Dataset source:** [UCI Machine Learning Repository – Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)

### Dataset overview

| Description              |  Value |
| ------------------------ | -----: |
| Original student records |  4,424 |
| Original columns         |     37 |
| Predictor variables      |     36 |
| Target variable          | Target |
| Missing values           |      0 |
| Duplicate records        |      0 |

### Original target distribution

| Student Outcome | Number of Students | Percentage |
| --------------- | -----------------: | ---------: |
| Graduate        |              2,209 |     49.93% |
| Dropout         |              1,421 |     32.12% |
| Enrolled        |                794 |     17.95% |
| **Total**       |          **4,424** |   **100%** |

For binary classification, the `Enrolled` category was excluded.

The final modelling dataset contained **3,630 students**:

- Graduate: 2,209
- Dropout: 1,421

The target variable was encoded as:

- Graduate = 0
- Dropout = 1

## 3. Exploratory Data Analysis (EDA)

Exploratory data analysis was performed to understand the dataset, investigate relationships between features, identify potential redundancy, and examine patterns associated with student outcomes.

### Data quality analysis

The dataset was examined for:

- Missing values.
- Duplicate records.
- Feature distributions.
- Categorical value frequencies.
- Target class distribution.
- Unusual or inconsistently interpreted category codes.

Categorical codes, including application modes, courses, and parental occupations, were investigated and mapped to readable descriptions for interpretation.

### Categorical feature analysis

Categorical variables were investigated using:

- Chi-square tests of independence.
- Cramér's V association measure.
- Dropout and graduation rate comparisons.

Some of the strongest associations with student outcome were:

| Feature                 | Cramér's V |
| ----------------------- | ---------: |
| Tuition fees up to date |     0.4411 |
| Course                  |     0.3430 |
| Application mode        |     0.3215 |
| Scholarship holder      |     0.3120 |

Cramér's V was used to understand the strength of association between categorical variables, while p-values were used to assess statistical evidence of association.

### Numerical feature analysis

Numerical variables were investigated using:

- Distribution analysis.
- Mann–Whitney U tests.
- Holm-adjusted p-values.
- Rank-biserial correlation.
- Spearman correlation analysis.

Age at enrollment showed the strongest numerical difference between graduates and dropouts among the investigated numerical features, with a rank-biserial correlation of approximately 0.368.

Previous qualification grade and admission grade had a Spearman correlation of approximately 0.58.

### Semester performance analysis

First- and second-semester academic performance was also explored to understand differences between student outcomes.

The analysis included:

- Semester approval rates.
- Zero-approved-unit patterns.
- Relationships between semester performance and student outcomes.
- Kruskal–Wallis tests and effect-size analysis.

Semester performance variables were used for exploratory analysis but excluded from the final admission-time prediction model to avoid target leakage.

## 4. Feature Selection

Feature selection was performed to reduce the number of predictors while maintaining model performance.

The initial admission-time feature set contained **24 features**.

### Feature reduction: 24 → 22

Redundancy analysis identified two features for removal:

- `Daytime/evening attendance`: perfectly associated with `Course` in the dataset.
- `Nacionality`: perfectly associated with `International`, while having a very weak association with the target.

### Feature reduction: 22 → 12

The remaining features were investigated through:

- Chi-square tests and Cramér's V for categorical associations.
- Mann–Whitney U tests and rank-biserial correlation for numerical feature differences.
- Numerical correlation analysis.
- Mutual Information screening.
- Logistic Regression permutation importance.
- Comparison of model performance using 22 and 12 features.

The reduced model maintained comparable validation performance, with slightly better ROC-AUC and PR-AUC in the recorded comparison.

Therefore, the smaller 12-feature model was selected as the final model.

### Final selected features

1. Tuition fees up to date
2. Course
3. Scholarship holder
4. Application mode
5. Age at enrollment
6. Previous qualification (grade)
7. Debtor
8. Gender
9. Admission grade
10. Mother's occupation
11. Father's occupation
12. Unemployment rate

## 5. Model Development

Multiple classification approaches were explored to establish baselines and compare predictive performance.

### Models investigated

- Dummy Classifier
- Business Rule baseline
- Logistic Regression
- Random Forest
- Tuned Logistic Regression
- Tuned Random Forest

### Final model

The final model is a **Logistic Regression pipeline**.

The preprocessing pipeline includes:

- OneHotEncoder for categorical features.
- StandardScaler for numerical features.
- Logistic Regression for classification.

### Training and testing split

A stratified 80/20 train-test split was used with `random_state=42`.

| Dataset      |   Records |
| ------------ | --------: |
| Training set |     2,904 |
| Testing set  |       726 |
| **Total**    | **3,630** |

A decision threshold of **0.40** was selected to improve dropout detection compared with the default threshold of 0.50.

## 6. Final Model Evaluation

The final model was evaluated using the held-out test dataset.

### Test performance

| Metric            | Result |
| ----------------- | -----: |
| Accuracy          | 76.58% |
| Dropout Precision | 68.39% |
| Dropout Recall    | 74.65% |
| Dropout F1-score  | 71.38% |
| ROC-AUC           | 0.8539 |
| PR-AUC            | 0.8228 |

### Confusion matrix

| Actual / Predicted | Graduate | Dropout |
| ------------------ | -------: | ------: |
| Graduate           |      344 |      98 |
| Dropout            |       72 |     212 |

The model correctly identified 212 out of 284 students who eventually dropped out.

The dropout recall of 74.65% indicates that the model identified approximately three out of every four dropout cases in the held-out test dataset.

## 7. Experiment Tracking with MLflow

MLflow was used to track and compare machine learning experiments.

The experiment tracking process included:

- Model configurations.
- Hyperparameters.
- Evaluation metrics.
- Baseline and model comparisons.
- Tuned model experiments.

The project uses a local SQLite-backed MLflow tracking database.

To launch the MLflow interface when the local tracking database is available:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open the tracking interface at:

`http://127.0.0.1:5000`

## 8. Streamlit Application

A Streamlit application was developed to make the trained model accessible through a user-friendly interface.

The application allows users to:

- Enter student admission information.
- Select categorical information using readable labels.
- Enter numerical student information.
- Generate a predicted academic outcome.
- View estimated dropout probability.
- View estimated graduate probability.
- Compare outcome probabilities using a bar chart.
- Review the submitted student information.

The application loads the saved 12-feature Logistic Regression model and its configuration.

## 9. Docker Deployment

Docker was used to containerize the Streamlit application and provide a consistent execution environment.

### Build the Docker image

```bash
docker build -t student-dropout-prediction .
```

### Run the container

```bash
docker run -d \
  --name student-dropout-app \
  -p 8501:8501 \
  student-dropout-prediction
```

### Access the application

`http://localhost:8501`

### View container logs

```bash
docker logs student-dropout-app
```

## 10. Project Structure

```text
student-dropout-prediction/
│
├── app.py
│
├── data/
│   ├── raw/
│   │   └── data.csv
│   └── README.md
│
├── models/
│   ├── student_dropout_model_12_features.joblib
│   ├── student_dropout_model_12_features_config.json
│   └── model_metadata.json
│
├── notebooks/
│   ├── eda.ipynb
│   ├── final_eda.ipynb
│   ├── baselines_modelling.ipynb
│   ├── experiment_tracking.ipynb
│   └── final_evaluation.ipynb
│
├── src/
│   └── config.py
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── CHARTER.md
├── MONITORING.md
├── monitoring_plan.md
└── README.md
```

**Note:** The raw dataset and local MLflow database are excluded from Git tracking. The dataset must be downloaded from the UCI source and placed in `data/raw/`. The trained model and its configuration must be available in `models/` for the deployed application to load.

## 11. Running the Project Locally

### Prerequisites

- Python 3.11
- Git
- Docker (optional)

### Clone the repository

```bash
git clone https://github.com/Mubhin77/student-dropout-prediction.git
```

Move into the project directory:

```bash
cd student-dropout-prediction
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Prepare the dataset

Download the dataset from the UCI Machine Learning Repository and place the original CSV file at:

```text
data/raw/data.csv
```

### Run the Streamlit application

```bash
streamlit run app.py
```

The application will be available at:

`http://localhost:8501`

## 12. Monitoring and Future Improvements

A model monitoring plan is documented in `monitoring_plan.md`.

The proposed monitoring activities include:

- Monitoring the number and distribution of predictions.
- Monitoring changes in input feature distributions.
- Evaluating model performance when actual student outcomes become available.
- Reviewing performance across student groups.
- Establishing model retraining procedures.
- Monitoring application availability and input data quality.

### Current limitations

- The model is trained on a specific historical higher education dataset.
- Performance may differ when applied to other institutions or student populations.
- The model identifies statistical patterns and does not establish the causes of student dropout.
- The current deployment demonstrates prediction functionality but does not implement automated production monitoring or automatic retraining.
- The model has not been validated as a live early-warning system.

### Future improvements

- Evaluate the model using data from additional institutions.
- Investigate fairness and performance across student groups.
- Implement automated data drift monitoring.
- Develop a structured model retraining workflow.
- Evaluate model calibration and additional classification approaches.
- Validate the system using prospective student data.

## 13. Conclusion

This project demonstrates an end-to-end machine learning workflow for predicting student dropout in higher education.

Starting with data exploration and statistical analysis, the project investigated feature relationships and redundancy, reduced the initial 24 admission-time features to 12 selected predictors, and developed a Logistic Regression classification model.

The final model achieved a test ROC-AUC of **0.8539** and dropout recall of **74.65%**.

MLflow was used for experiment tracking, while Streamlit and Docker were used to make the trained model accessible through a web application.

The system is intended as a demonstration of machine learning for educational decision support. Its predictions should be interpreted as estimates and should not replace institutional review or individual student assessment.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- MLflow
- Streamlit
- Docker
- Git and GitHub

## Project Repository

[GitHub – Student Dropout Prediction](https://github.com/Mubhin77/student-dropout-prediction)

## Dataset Source

[UCI Machine Learning Repository – Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
