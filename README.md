## Live Demo

- [Live Application](https://telecom-customer-churn-predictor-dd4i.onrender.com/)
- [Swagger API Documentation](https://telecom-customer-churn-predictor-dd4i.onrender.com/docs)

The application is deployed on Render using Docker.
The frontend and FastAPI backend are served through
a single web service.

Note: The free Render instance may take 50 seconds
or more to respond after inactivity.
# Telecom Customer Churn Predictor

A telecom retention team has time to contact only some customers. This prototype scores a customer's account details for churn, meaning the customer leaves the service. The score could help prioritize a call. Whether a call actually improves retention would require a separate experiment.

## Dataset

[Telco Customer Churn on Kaggle, uploaded by BlastChar](https://www.kaggle.com/datasets/blastchar/telco-customer-churn). The source credits IBM Sample Data Sets. The original CSV downloaded from Kaggle is included in data/. It contains 7,043 distinct customer IDs and 21 columns. Churn records whether a customer left within the last month. Treat the evaluation as a retrospective exercise on sample data.

## Run on your Mac

Unzip and open Terminal in the telecom-churn folder, where train.py lives. Use Python 3.11 or 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m uvicorn app:app
```

Training prints the evaluation and creates churn_model.joblib. Open http://127.0.0.1:8000/docs and choose POST /predict → Try it out → Execute with this body:

```json
{"tenure": 2, "MonthlyCharges": 85, "Contract": "Month-to-month", "InternetService": "Fiber optic"}
```

Expected response:

```json
{"predicted_churn": true, "churn_probability": 0.662}
```

## Follow train.py from top to bottom

1. Choose the four inputs and encode Churn as 1 for Yes and 0 for No.
2. Split the rows before learning anything from them. There are 4,225 training, 1,409 validation and 1,409 test customers. Stratification keeps the churn rate similar across groups.
3. Train each candidate with the same four features and training customers. One-hot encoding turns contract and internet service into indicator columns. Standardization keeps monthly charges from dominating KNN distances simply because of their units.
4. Score the validation customers. Sort by the score for class 1 and take the first 100. Count their actual churn labels. The model with the largest count wins. Equal scores keep their order in the shuffled split. Tied models follow the original list order.
5. Refit the winner on training plus validation data, evaluate on test customers, then save its pipeline. The API calls predict_proba on that saved pipeline for each new customer.

## Why these five?

| Model | How it scores a customer | Churners in validation top 100 |
| --- | --- | ---: |
| Logistic regression | Combines weighted account features into one risk score | 76 |
| Decision tree | Asks up to four successive feature questions, then uses the churn rate in the resulting group | 81 |
| Random forest | Averages scores across trees trained with randomness in the data and features | 77 |
| KNN | Uses the fraction who churned among the 25 nearest training customers | 79 |
| Gradient boosting | Adds small trees in sequence to improve the scores from earlier trees | 79 |

These are fixed configurations. One validation split gives a comparison for this project. A difference of two customers could change with a different split, particularly when tree leaves give many customers the same score.

## Three interview questions

**Why did you choose the decision tree when logistic regression had higher validation accuracy?** The scenario gives the team 100 calls. Overall accuracy measures decisions across all customers at a fixed cutoff. For the smaller call list I care how many actual churners rank near the top. The tree found 81 in its first 100, compared with 76 for logistic regression.

**What happened after model selection?** On the 1,409 test accounts the tree found 67 churners in the top 100. A random list of 100 would contain 26.5 on average because 374 of the 1,409 customers churned. The tree had about 2.5 times the random churn rate in its list. This measures targeting quality. Measuring whether calls prevent churn would require an intervention study. The test partition was also used to report the earlier single-model prototype; the five-model selection here uses only validation results.

**How does the API score differ from a 100-person call list?** The API scores one customer. For a list, the evaluation function ranks scores across many customers, so its cutoff depends on the group. The API also reports whether the individual score exceeds 0.5. The decision tree achieved 79.3% test accuracy at that cutoff.

## Résumé bullet after you reproduce the results

Compared five scikit-learn models on 7,043 telecom customer records, selected a shallow decision tree by precision at 100, and served churn scores through FastAPI. The top 100 test accounts contained 67 churners, about 2.5 times the rate expected from random selection.
