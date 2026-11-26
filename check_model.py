import joblib
import pandas as pd

model = joblib.load("churn_model.joblib")

preprocessor = model.steps[0][1]
classifier = model.steps[-1][1]

features = preprocessor.get_feature_names_out()
importance = classifier.feature_importances_

df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

print(df.sort_values("Importance", ascending=False))