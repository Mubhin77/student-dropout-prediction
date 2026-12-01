# 🎓 Student Dropout Prediction Using Machine Learning

An end-to-end machine learning project that predicts whether a higher education student is likely to graduate or drop out using demographic, academic, and socioeconomic information.

The project demonstrates a complete machine learning workflow, including data preprocessing, exploratory data analysis (EDA), statistical analysis, feature selection, model development, experiment tracking, evaluation, and deployment using Streamlit and Docker.

<p align="center">
  <a href="https://mubhin77-student-dropout-prediction-app-cmppbg.streamlit.app/">
    <strong>🚀 View Live Application</strong>
  </a>
</p>

---

## 1. Project Overview

Student dropout is a significant challenge for higher education institutions. Identifying students who may be at risk of dropping out can help institutions understand student retention patterns and provide appropriate academic support.

The objective of this project is to develop a machine learning classification system that predicts whether a student will eventually graduate or drop out based on information available at the time of admission.

| Project Detail       | Description                      |
| -------------------- | -------------------------------- |
| Domain               | Education                        |
| Problem Type         | Supervised Binary Classification |
| Programming Language | Python                           |
| Final Algorithm      | Logistic Regression              |
| Selected Features    | 12                               |
| Experiment Tracking  | MLflow                           |
| Web Application      | Streamlit                        |
| Containerization     | Docker                           |
| Deployment           | Streamlit Community Cloud        |

**Prediction classes:**

- Graduate (0)
- Dropout (1)

Students with an `Enrolled` outcome were excluded from the binary classification task.

## 2. Dataset

This project uses the **Predict Students' Dropout and Academic Success** dataset from the UCI Machine Learning Repository.

**Dataset source:** [UCI Machine Learning Repository – Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)

### Dataset Overview

| Description              |  Value |
| ------------------------ | -----: |
| Original student records |  4,424 |
| Original columns         |     37 |
| Predictor variables      |     36 |
| Target variable          | Target |
| Missing values           |      0 |
| Duplicate records        |      0 |

### Original Target Distribution

| Student Outcome | Number of Students | Percentage |
| --------------- | -----------------: | ---------: |
| Graduate        |              2,209 |     49.93% |
| Dropout         |              1,421 |     32.12% |
| Enrolled        |                794 |     17.95% |
| **Total**       |          **4,424** |   **100%** |

For binary classification, the `Enrolled` category was excluded.

The final modelling dataset contained **3,630 student records**:

- Graduate: 2,209
- Dropout: 1,421

The target variable was encoded as:

- Graduate = 0
- Dropout = 1

## 3. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the structure, quality, distributions, and relationships within the dataset.

The analysis focused on identifying patterns associated with student outcomes, investigating relationships between predictors, detecting potential redundancy, and supporting feature selection.

### 3.1 Data Understanding and Quality Checks

The initial dataset was examined through:

- Dataset dimensions and data types.
- First and last records.
- Missing-value analysis.
- Duplicate-record detection.
- Unique categorical values.
- Feature distributions.
- Target class distribution.

The original dataset contained no missing values or duplicate records.

Categorical variables, including application modes, courses, and parental occupations, were also investigated to understand their encoded values. Relevant category codes were mapped to readable descriptions to improve interpretation.

The original target variable contained three outcomes: Graduate, Dropout, and Enrolled.

Since this project focused on distinguishing graduates from dropouts, the Enrolled category was excluded, leaving 3,630 records for binary classification.

### 3.2 Categorical Feature Analysis

Categorical variables were investigated using:

- Chi-square tests of independence.
- Cramér's V association measure.
- Dropout and graduation rate comparisons.

The Chi-square test was used to investigate whether categorical predictors were statistically associated with student outcomes.

Cramér's V was used to measure the strength of these associations. Its value ranges from 0 to 1, with higher values indicating stronger associations.

Some of the strongest categorical associations with student outcome were:

| Feature                 | Cramér's V |
| ----------------------- | ---------: |
| Tuition fees up to date |     0.4411 |
| Course                  |     0.3430 |
| Application mode        |     0.3215 |
| Scholarship holder      |     0.3120 |
| Debtor                  |     0.2658 |
| Gender                  |     0.2508 |

These findings highlighted the relevance of financial, academic, and demographic characteristics when investigating differences between graduates and dropouts.

### 3.3 Numerical Feature Analysis

Numerical variables were investigated using:

- Distribution analysis.
- Mann–Whitney U tests.
- Holm-adjusted p-values.
- Rank-biserial correlation.
- Spearman correlation analysis.

The Mann–Whitney U test was used to compare numerical feature distributions between graduates and dropouts without assuming normally distributed data.

Rank-biserial correlation was used to understand the magnitude and direction of differences between the two groups.

Some of the results included:

| Feature                      | Rank-biserial Correlation |
| ---------------------------- | ------------------------: |
| Age at enrollment            |                     0.368 |
| Admission grade              |                    -0.155 |
| Previous qualification grade |                    -0.137 |
| GDP                          |                    -0.073 |

Age at enrollment showed the strongest numerical difference between graduates and dropouts among the investigated numerical features.

These results helped identify numerical variables that showed meaningful differences between the two student outcome groups.

### 3.4 Correlation and Redundancy Analysis

Correlation and association analysis was performed to investigate relationships between predictors and identify potentially redundant variables.

**Numerical correlation analysis**

Pearson and Spearman correlation were used to examine relationships between numerical variables.

The Spearman correlation between previous qualification grade and admission grade was approximately 0.58, indicating a moderate positive relationship.

An absolute correlation threshold of 0.70 was used during numerical redundancy screening. No numerical feature pair exceeded this threshold, so neither grade feature was removed based on this analysis.

**Categorical redundancy analysis**

Cramér's V was used to investigate relationships between categorical predictors.

Two perfectly associated feature pairs were identified:

- Course and Daytime/evening attendance.
- Nacionality and International.

Both pairs had a Cramér's V value of 1.00.

As a result:

- `Daytime/evening attendance` was removed because Course already represented the same information in the dataset.
- `Nacionality` was removed while `International` was retained.

This reduced the initial 24 admission-time predictors to 22.

### 3.5 Semester Performance Analysis

First- and second-semester academic performance was investigated to understand differences between Graduate, Dropout, and Enrolled students.

The analysis included:

- Curricular units enrolled.
- Curricular units approved.
- Semester approval rates.
- Students with zero approved curricular units.
- Relationships between first- and second-semester performance.

Semester approval rate was calculated as:

\[
\text{Approval Rate} =
\frac{\text{Approved Units}}{\text{Enrolled Units}}
\times 100
\]

Some important findings included:

| Finding                                         | Result |
| ----------------------------------------------- | -----: |
| Dropouts with zero approved units in semester 1 | 36.68% |
| Dropouts with zero approved units in semester 2 | 48.36% |
| Graduates with full approval in semester 1      | 65.37% |
| Graduates with full approval in semester 2      | 64.25% |

The Kruskal–Wallis test was used to compare semester approval-rate distributions across the three student outcome groups.

| Semester        | H-statistic | Epsilon-squared |
| --------------- | ----------: | --------------: |
| First semester  |   1941.0841 |          0.4572 |
| Second semester |   2324.5156 |          0.5476 |

The results indicated substantial differences in academic performance distributions between the student outcome groups.

Semester performance variables were used for exploratory analysis but excluded from the final admission-time prediction model to avoid target leakage.

### 3.6 EDA Summary

The EDA revealed several important patterns:

- Tuition payment status, course, application mode, and scholarship status showed relatively strong categorical associations with student outcomes.
- Age at enrollment showed the strongest numerical difference between graduates and dropouts among the investigated numerical features.
- Some categorical predictors contained redundant information.
- First- and second-semester academic performance differed substantially across student outcome groups.
- Semester performance variables were unsuitable for an admission-time prediction model because they become available only after enrollment.

The findings informed the subsequent feature selection and model development stages.

## 4. Feature Selection

Feature selection was performed to reduce the number of admission-time predictors while maintaining model performance.

The initial feature set contained **24 admission-time features**.

### Feature Reduction: 24 → 22

Redundancy analysis identified two features for removal:

1. `Daytime/evening attendance`: perfectly associated with Course.
2. `Nacionality`: perfectly associated with International.

This reduced the predictor set from 24 to 22 features.

### Feature Reduction: 22 → 12

The remaining predictors were investigated through:

- Chi-square tests and Cramér's V for categorical associations.
- Mann–Whitney U tests and rank-biserial correlation for numerical feature differences.
- Numerical correlation analysis.
- Mutual Information screening.
- Logistic Regression permutation importance.
- Model-performance comparison using the 22-feature and 12-feature sets.

The reduced 12-feature model maintained comparable validation performance, with slightly better ROC-AUC and PR-AUC in the recorded comparison.

Therefore, the smaller feature set was selected as the final model input.

### Final Selected Features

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

### Models Investigated

- Dummy Classifier
- Business Rule baseline
- Logistic Regression
- Random Forest
- Tuned Logistic Regression
- Tuned Random Forest

### Final Model

The final model is a **Logistic Regression pipeline**.

The preprocessing pipeline includes:

- OneHotEncoder for categorical features.
- StandardScaler for numerical features.
- Logistic Regression for classification.

### Training and Testing Split

A stratified 80/20 train-test split was used with `random_state=42`.

| Dataset      |   Records |
| ------------ | --------: |
| Training set |     2,904 |
| Testing set  |       726 |
| **Total**    | **3,630** |

A decision threshold of **0.40** was selected to improve dropout detection compared with the default threshold of 0.50.

## 6. Final Model Evaluation

The final model was evaluated using the held-out test dataset.

### Test Performance

| Metric            | Result |
| ----------------- | -----: |
| Accuracy          | 76.58% |
| Dropout Precision | 68.39% |
| Dropout Recall    | 74.65% |
| Dropout F1-score  | 71.38% |
| ROC-AUC           | 0.8539 |
| PR-AUC            | 0.8228 |

### Confusion Matrix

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
- Baseline comparisons.
- Tuned model experiments.

The project uses a local SQLite-backed MLflow tracking database.

To launch the MLflow interface when the local tracking database is available:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open the interface at:

`http://127.0.0.1:5000`

## 8. Streamlit Web Application

A Streamlit application was developed to make the trained model accessible through a user-friendly web interface.

### Application Features

- Enter student demographic and academic information.
- Select categorical information using readable labels.
- Enter numerical student information.
- Generate a predicted student outcome.
- View estimated dropout probability.
- View estimated graduation probability.
- Compare prediction probabilities through a visualization.

The application loads the saved 12-feature Logistic Regression model and its configuration to generate predictions.

### Live Deployment

The application is deployed using **Streamlit Community Cloud**.

<https://mubhin77-student-dropout-prediction-app-cmppbg.streamlit.app/>

**[🚀 Open the Student Dropout Prediction Application](https://mubhin77-student-dropout-prediction-app-cmppbg.streamlit.app/)**

The deployed application allows users to interact with the trained model directly through a web browser without needing to install the project locally.

## 9. Docker Deployment

Docker was used to containerize the Streamlit application and provide a consistent execution environment.

### Build the Docker Image

```bash
docker build -t student-dropout-prediction .
```

### Run the Container

```bash
docker run -d \
  --name student-dropout-app \
  -p 8501:8501 \
  student-dropout-prediction
```

### Access the Application

`http://localhost:8501`

### View Container Logs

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
|   ├── mlruns
|   |   └── model_metadata.json
|   |   └── student_dropout_model.joblib
|   ├── reports
|   |   └── model_comparison.csv
|   |   └── threshold_comparison.csv
|   |   └── validation_errors.csv
│   ├── final_eda.ipynb
│   ├── eda.ipynb
│   ├── final_eda.ipynb
│   ├── baselines_modelling.ipynb
│   ├── experiment_tracking.ipynb
│   └── final_evaluation.ipynb
│
├── src/
│   └── config.py
│   └── data.py
│   └── evaluate.py
│   └── features.py
│   └── predict.py
│   └── train.py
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

## 11. Running the Project Locally

### Prerequisites

- Python 3.11
- Git
- Docker (optional)

### Clone the Repository

```bash
git clone https://github.com/Mubhin77/student-dropout-prediction.git
```

Move into the project directory:

```bash
cd student-dropout-prediction
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Prepare the Dataset

Download the dataset from the UCI Machine Learning Repository and place the original CSV file at:

```text
data/raw/data.csv
```

### Run the Streamlit Application

```bash
streamlit run app.py
```

The application will be available at:

`http://localhost:8501`

## 12. Monitoring, Limitations and Future Improvements

A model monitoring plan is documented in `monitoring_plan.md`.

### Proposed Monitoring Activities

- Monitor the number and distribution of predictions.
- Monitor changes in input feature distributions.
- Evaluate model performance when actual student outcomes become available.
- Review performance across student groups.
- Establish model retraining procedures.
- Monitor application availability and input data quality.

### Limitations

- The model is trained on a specific historical higher education dataset.
- Performance may differ when applied to other institutions or student populations.
- The model identifies statistical patterns and does not establish the causes of student dropout.
- Excluding currently enrolled students means the model distinguishes graduates from dropouts rather than predicting all three original outcomes.
- The current deployment demonstrates prediction functionality but does not implement automated production monitoring or automatic retraining.
- The model has not been validated as a live early-warning system using prospective student data.

### Future Improvements

- Evaluate the model using data from additional institutions.
- Investigate fairness and performance across student groups.
- Implement automated data drift monitoring.
- Develop a structured model retraining workflow.
- Evaluate model calibration and additional classification approaches.
- Validate the system using prospective student data.

## 13. Conclusion

This project demonstrates an end-to-end machine learning workflow for predicting student dropout in higher education.

Starting with data exploration and statistical analysis, the project investigated feature relationships and redundancy, reduced the initial 24 admission-time predictors to 12 selected features, and developed a Logistic Regression classification model.

The final model achieved a test ROC-AUC of **0.8539** and dropout recall of **74.65%**.

MLflow was used for experiment tracking, while Streamlit and Docker were used to make the trained model accessible through a web application.

The deployed system demonstrates the potential of machine learning as a decision-support tool for understanding student dropout risk and supporting student retention initiatives.

Predictions should be interpreted as estimates and should not replace institutional review or individual student assessment.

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
- Git
- GitHub

## Project Repository

[GitHub – Student Dropout Prediction](https://github.com/Mubhin77/student-dropout-prediction)

## Live Application

[Student Dropout Prediction – Streamlit](https://mubhin77-student-dropout-prediction-app-cmppbg.streamlit.app/)

## Dataset Source

[UCI Machine Learning Repository – Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
