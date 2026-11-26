import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def evaluate(model, features, labels):
    scores = pd.Series(model.predict_proba(features)[:, 1], index=features.index)
    # For equal scores, keep the order in the seeded, shuffled split.
    call_list = scores.nlargest(100).index
    hits = int(labels.loc[call_list].sum())
    accuracy = accuracy_score(labels, model.predict(features))
    return {"churners_in_100": hits, "accuracy": accuracy}


data = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
numeric = ["tenure", "MonthlyCharges"]
categorical = ["Contract", "InternetService"]
X = data[numeric + categorical]
y = data["Churn"].map({"No": 0, "Yes": 1})

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=42
)

models = {
    "Logistic regression": LogisticRegression(),
    "Decision tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=10, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=25),
    "Gradient boosting": GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=42),
}

results = {}
pipelines = {}
for name, classifier in models.items():
    preprocess = ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    pipeline = make_pipeline(preprocess, classifier)
    pipeline.fit(X_train, y_train)
    results[name] = evaluate(pipeline, X_val, y_val)
    pipelines[name] = pipeline

# Ties go to the first model listed above, a fixed order chosen before evaluation.
comparison = pd.DataFrame.from_dict(results, orient="index")
print("Validation results:")
print(comparison.round(3))
winner = comparison["churners_in_100"].idxmax()
model = pipelines[winner]
model.fit(X_dev, y_dev)
print("Selected model:", winner)
print("Test results:", evaluate(model, X_test, y_test))
print("Expected churners in 100 random calls:", round(100 * y_test.mean(), 1))
print(classification_report(y_test, model.predict(X_test), target_names=["Stayed", "Churned"]))
joblib.dump(model, "churn_model.joblib")
