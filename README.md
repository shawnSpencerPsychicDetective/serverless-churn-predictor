# Serverless Churn Prediction Pipeline 🚀

An end-to-end MLOps project that predicts customer churn using a Random Forest classifier. The model is trained locally, tracked via MLflow, containerized with Docker, and served as a scalable REST API on Hugging Face Spaces.

## 🏗 Architecture
* **Training:** Scikit-Learn (Random Forest)
* **Experiment Tracking:** MLflow (hosted on DagsHub)
* **API Framework:** FastAPI
* **Containerization:** Docker
* **Deployment:** Hugging Face Spaces (Cloud Run equivalent)

## 🛠 Usage
You can test the live API endpoint here:
`https://kyfaskeyn-churn-predictor.hf.space/docs`

### Sample Request (JSON)
```json
{
  "Contract": "Month-to-month",
  "InternetService": "Fiber optic",
  "TotalCharges": 100.50
}
