# ✈️ Airline Passenger Satisfaction Prediction Using Machine Learning

> A machine learning app that predicts whether an airline passenger will be satisfied with their flight, and explains which factors drove the prediction (~95% test accuracy).

---
## 🎬 Demo

<p align="center">
  <img src="https://github.com/user-attachments/assets/89260aca-f8e3-429d-80ec-ece627584a1c" alt="Predict tab" width="48%">
  <img src="https://github.com/user-attachments/assets/ad48d8cc-e544-428a-9c0c-9ea9985c0618" alt="Prediction result" width="48%">
</p>

The Streamlit app has three tabs:

- **Predict:** enter passenger details, trip details, 14 service ratings and delays, then get a prediction plus a chart of the top factors behind it.
- **📈 Model Performance:** the comparison of all seven models and the top features of the XGBoost model.
- **ℹ️ About:** the problem, how it works, and limitations.

---

## 📌 Problem Statement and Impact

Airlines survey passengers after flights, but a survey only tells them what already happened. By the time results arrive, the flight is over and the passenger has already formed an opinion.

This project is a supervised **binary classification** problem. It learns from past survey responses to predict whether a passenger is **Satisfied** or **Neutral/Dissatisfied**, and shows which factors pushed the prediction either way.

### 🎯 Project Objectives

- Analyze historical survey data to understand what is associated with passenger satisfaction.
- Perform Exploratory Data Analysis (EDA) to find patterns, distributions and outliers.
- Clean and preprocess the data without leaking test information into training.
- Encode categorical variables and scale numerical features.
- Balance the classes and compare six classification algorithms.
- Combine the best three into a voting ensemble and evaluate it with appropriate metrics.
- Deploy the model as an interactive Streamlit app with per-prediction explanations.

### 👥 Who Benefits and How

| Who | Benefit |
|---|---|
| Customer experience teams | See which service areas move satisfaction the most, so improvement budgets go where they matter. |
| Operations teams | Understand how delays and in-flight services relate to satisfaction. |
| Marketing and loyalty teams | Spot passenger segments (e.g. disloyal customers, personal travellers) that tend to be less satisfied. |
| Students and learners | A complete end-to-end example: cleaning, modelling, ensembling and deployment. |

---

## 📊 Dataset

The project uses the **Airline Passenger Satisfaction** survey dataset. <!-- confirm and add the exact Kaggle link you used -->

- **Dataset Source** (https://drive.google.com/file/d/1RBuLzs_3pO1sh5JHki83JJSoPZpF-TCg/view?usp=drive_link)
- **Dataset File:** `airline.csv`
- **Number of Records:** 25,976
- **Number of Columns:** 25 (23 features after dropping the two index/ID columns, plus the target)
- **Missing Values:** only `Arrival Delay in Minutes` (83 nulls)
- **Duplicates:** none found
- **Problem Type:** Binary Classification

### Target Variable

The target column is `satisfaction`.

- **neutral or dissatisfied:** 56.1% of passengers
- **satisfied:** 43.9% of passengers

### Features Description

**1. Passenger Information**
- Gender (`Gender`)
- Loyalty (`Customer Type`: loyal / disloyal)
- Age (`Age`, ranges from 7 to 85)

**2. Trip Information**
- Purpose (`Type of Travel`: business / personal)
- Cabin (`Class`: Eco, Eco Plus, Business)
- Distance (`Flight Distance`, 31 to 4,983 miles)

**3. Service Ratings (0 to 5, where 0 = not applicable)**
- Inflight wifi service, Departure/Arrival time convenient, Ease of Online booking, Gate location
- Food and drink, Online boarding, Seat comfort, Inflight entertainment
- On-board service, Leg room service, Baggage handling, Checkin service
- Inflight service, Cleanliness

**4. Delays**
- Departure Delay in Minutes
- Arrival Delay in Minutes

---

## 🛠️ Approach

```
Raw CSV
  → drop ID/index columns, check duplicates and impossible values
  → 80/20 train-test split (random_state=42)
  → IQR outlier capping (limits learned on train only)
  → median imputation for Arrival Delay (learned on train only)
  → encoding: ordinal for Class, label encoding for the binary columns
  → StandardScaler on numeric + rating columns (fit on train only)
  → SMOTE on the training set to balance the classes
  → train 6 models, compare them
  → Voting Classifier of the best 3 (XGBoost + Random Forest + Decision Tree)
  → save with joblib → serve with Streamlit
```

### 🔍 Exploratory Data Analysis (EDA)

- Dataset dimensions, data types and summary statistics.
- Missing value and duplicate checks.
- Range checks for impossible values (age, distance, negative delays, ratings outside 0 to 5). None were found.
- Boxplots to identify outliers in Age, Flight Distance and both delay columns.
- Target distribution check, which showed a moderate class imbalance.

### ⚙️ Data Preprocessing

**1. Data Cleaning**
- Dropped the non-informative `id` and `Unnamed: 0` columns.
- Imputed the missing `Arrival Delay in Minutes` values with the training-set median (0 minutes).

**2. Train-Test Split**
- 80:20 split with `random_state=42`, done **before** any learning-based preprocessing to avoid data leakage.

**3. Outlier Handling**
- Capped Age, Flight Distance and both delay columns using the 1.5 × IQR rule, with limits learned from the training set only. No rows were removed.

**4. Encoding Categorical Variables**
- `Class` mapped manually in its natural order (Eco = 0, Eco Plus = 1, Business = 2).
- Label Encoding for `Gender`, `Customer Type` and `Type of Travel` (each has two values), and for the target.

**5. Feature Scaling**
- Standard Scaling on the numeric columns and the 14 ratings, fitted on the training set only.

**6. Handling Class Imbalance**
- SMOTE applied to the training set only. The test set keeps its real distribution.

### 🤖 Modelling

Six algorithms were trained and compared: Logistic Regression, Naive Bayes, SVM, Decision Tree, Random Forest and XGBoost. The three best (XGBoost, Random Forest, Decision Tree) were combined into a **Voting Classifier**, which is the final model. Per-prediction explanations in the app use TreeSHAP values from the XGBoost member of the ensemble.

---

## 📈 Results

Evaluated on a held-out test set of 5,196 passengers. Precision, recall and F1 are for the *satisfied* class.

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression | 85.9% | 83.8% | 83.5% | 83.7% |
| Naive Bayes | 84.9% | 85.0% | 79.0% | 81.9% |
| SVM | 90.2% | 85.5% | 93.2% | 89.2% |
| Decision Tree | 93.3% | 91.8% | 92.8% | 92.3% |
| Random Forest | 95.1% | 95.0% | 93.6% | 94.3% |
| **XGBoost** | **95.6%** | **95.5%** | **94.3%** | **94.9%** |
| Voting Classifier (final) | 95.3% | 95.2% | 94.0% | 94.6% |

The tree-based models clearly beat the linear and probabilistic models. The voting ensemble performs about the same as XGBoost alone (95.3% vs 95.6%), so its benefit here is stability from combining three models, not extra accuracy.

---

## 💡 Key Insights and Findings

1. **Tree-based models fit this data best.** Satisfaction depends on interactions (e.g. travel type combined with class and service quality), which linear models and Naive Bayes capture poorly.
2. **Online boarding has the strongest link to satisfaction** among the service ratings (correlation of 0.49 with the target). Passengers who rated it 5 were satisfied about 87% of the time, versus about 11% to 15% for ratings 1 to 3.
3. **Comfort and in-flight experience come next:** Inflight entertainment (0.40), Seat comfort (0.35), On-board service (0.32), Cleanliness (0.31) and Leg room (0.31).
4. **Gate location and Departure/Arrival time convenience barely matter** (correlation close to zero).
5. **Who is travelling matters a lot.** About 59% of business travellers were satisfied versus 10% of personal travellers. Loyal customers were satisfied 48% of the time versus 25% for disloyal customers. Business class passengers were satisfied 70% of the time versus 19% in Eco.
6. **Delays hurt, but less than you might expect.** Satisfaction fell from about 48% with no arrival delay to about 35% with delays over an hour.
7. **A rating of 0 ("not applicable") behaves differently from a low rating.** For example, wifi rated 0 is almost always followed by "satisfied", while wifi rated 1 to 3 is not. The app labels 0 clearly as "not applicable".

> These are associations in one survey, not proof of cause and effect.

---

## 🧩 Challenges Faced

| Challenge | How it was handled |
|---|---|
| **Data leakage risk:** outlier limits, medians and scaling computed on the full dataset would leak test information. | Split the data first and learned every preprocessing step on the training set only. The same saved values are reused for the test set and in the app. |
| **Class imbalance** (56% / 44%). | Applied SMOTE to the training set only and kept the test set untouched. |
| **Missing values** in Arrival Delay (83 rows). | Median imputation, with the median taken from the training set. |
| **Outliers** in Age, Flight Distance and delays. | IQR capping instead of deleting rows, so no data is lost. The app applies the same limits to user input and tells the user when a value was capped. |
| **Mismatch between training and app preprocessing.** The model fails or gives wrong results if column order or scaling differs. | Saved the exact column list and the fitted scaler. The app rebuilds each input row in that order and scales only the columns the scaler was fitted on. |
| **Explaining an ensemble.** A voting classifier has no single feature importance. | Pulled the fitted XGBoost member out of the ensemble and used its built-in TreeSHAP contributions for per-prediction explanations. |
| **Unrealistic or inconsistent user input** in the app. | Added input limits matching the training data, plus soft warnings (all ratings 0, very different arrival and departure delays) that warn but still predict. |

---

## 🚀 How to Run Locally

**Prerequisites:** Python 3.9+ and Git.

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Airline-Passenger-satisfaction-.git
cd Airline-Passenger-satisfaction-

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

To re-run the training notebook, install its extra dependencies:

```bash
pip install imbalanced-learn seaborn jupyter
jupyter notebook project.ipynb
```

> Use the same scikit-learn and XGBoost versions to load the saved model as were used to train it, or pickled models may fail to load.

### 📁 Repository Structure

- `app.py` – Streamlit app.
- `project.ipynb` – Jupyter Notebook with data analysis, preprocessing, modelling and evaluation.
- `airline.csv` – Dataset used for the project.
- `model/` – Saved model, encoders, scaler and column list (must sit next to `app.py`; regenerate by running the notebook).
- `requirements.txt` – Python dependencies for the app.
- `README.md` – Project documentation.

---

## ⚠️ Limitations and Future Improvements

### Limitations

- Trained on a single survey, so it may not transfer to other airlines, routes or time periods.
- It finds patterns, not causes. A high-impact feature does not prove that improving it will raise satisfaction.
- Very unusual inputs (e.g. extremely long delays) are less reliable, and extreme values are capped.
- Hyperparameters were mostly left at defaults, and results come from a single train/test split.
- The Model Performance tab shows numbers copied from the notebook, so it must be updated by hand if the model is retrained.

### Future Improvements

- Tune hyperparameters with cross-validation (e.g. `GridSearchCV` or Optuna).
- Report cross-validated scores and confidence intervals instead of a single split.
- Try soft voting, stacking, or LightGBM/CatBoost.
- Add a batch mode: upload a CSV and download predictions.
- Show global SHAP summary plots, a confusion matrix and an ROC curve in the app.
- Add unit tests and a CI check that the app loads the model.
- Containerise with Docker and deploy to a cloud platform such as AWS.

**Project Status:** Completed as a demonstration project, open to improvements.

---

## 🧰 Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas, NumPy | Data manipulation and numerical operations |
| Matplotlib, Seaborn | Data visualization |
| Scikit-learn | Preprocessing, baseline models, evaluation, voting ensemble |
| XGBoost | Gradient boosting model and TreeSHAP explanations |
| imbalanced-learn | SMOTE for class balancing |
| Streamlit | Interactive web app |
| Joblib | Saving and loading the model and preprocessing objects |
| Jupyter Notebook | Development environment |
