# 🧬 Colorectal Cancer Patient Survival Prediction using MLflow, DagsHub, Docker Flask & Kubeflow pipeline 
(configured kubeflow, Minikube-based Kubernetes clusters for future deployment)

An **end-to-end ML + MLOps project** that predicts whether a colorectal cancer patient would survive post-diagnosis based on clinical and lifestyle factors.
The project combines **Machine Learning modeling** with modern **MLOps practices** like experiment tracking, containerization, and pipeline design using tools such as **MLflow**, **DagsHub**, **Docker**, and **Flask**.

#### 🎥 **Project Walkthrough:** [Demo😊](https://vimeo.com/1123597991)

## 🎯 Project Overview

This is a **classification problem** where the goal is to predict **patient survival (Yes/No)**.
The project was divided into two major parts:

1. **ML Modeling & Web Application** – developing and evaluating the predictive model, and building a Flask-based web interface for real-time inference.
2. **MLOps Integration & Pipeline Design** – implementing reproducibility, experiment tracking, and containerized workflows inspired by cloud-native MLOps practices.

---

## 🧪 1. Experiment Tracking – MLflow + DagsHub

Instead of tracking experiments locally, MLflow was integrated with **DagsHub** to enable:

* Cloud-based logging of metrics, parameters, and model artifacts.
* Version control through Git integration.
* Easy experiment comparison and visualization directly on DagsHub.

This setup ensured that all model experiments were reproducible and accessible remotely.

---

## 🐳 2. Containerization with Docker & DockerHub

After completing the model, the entire workflow was **containerized** using Docker for portability and reproducibility:

* A **Dockerfile** defined all dependencies and execution steps.
* The Docker image was pushed to **DockerHub**.
* This image was later used both for local deployment via Flask and for testing pipeline automation using Kubeflow components.

---

## ⚙️ 3. Workflow Automation & Kubeflow Pipelines (Conceptual Design)

A **Kubeflow v2 pipeline** was created to define the ML workflow structure:

1. **Data Processing Component** – preprocessing and feature engineering.
2. **Model Training Component** – training and evaluation.

The pipeline YAML and component scripts were built and tested locally, with future scalability in mind for cloud or Minikube-based Kubernetes clusters.

> Note: The final deployment was executed through Flask locally, not through Kubernetes or Minikube.

---

## 🧱 4. Flask-Based Deployment

A **Flask web application** was developed to serve the trained model.

* The app loads the model, scaler, and label encoders from serialized files.
* Users can input patient data via a simple web interface.
* Predictions are displayed in real time.
* Currently deployed **locally**, but ready for container-based scaling or cloud deployment.

---

## 📊 5. Dataset 

* **Dataset Source:** Kaggle (synthetic colorectal cancer dataset).


## 🤖 6. Model Training & Evaluation

* **Algorithm:** GradientBoostingClassifier
* **Hyperparameter Tuning:** RandomizedSearchCV
* **Evaluation Metrics:** ROC-AUC ≈ 0.4971, Accuracy: 0.59, Precision: 0.55

Due to the synthetic nature of the dataset and the class imbalance (which was not improved even by using the SMOTE technique), the model's performance was modest.
However, the primary goal was to **demonstrate an MLOps-integrated ML pipeline**, not just model optimization.

---

## ✅ Tools & Technologies Used

| Category                       | Tools / Frameworks                                 |
| ------------------------------ | -------------------------------------------------- |
| **Machine Learning**           | Scikit-learn, Gradient Boosting, Chi-Square, ANOVA |
| **MLOps**                      | MLflow, DagsHub, Docker, DockerHub                 |
| **Pipeline Design (Explored)** | Kubeflow Pipelines, Minikube, Kubernetes           |
| **Web Deployment**             | Flask                                              |
| **Languages**                  | Python                                             |
| **Data Source**                | Kaggle (Colorectal Cancer Dataset)                 |

---

## 🚀 How It Works (High-Level)

1. **MLflow + DagsHub** track and store experiment metrics and artifacts.
2. **Docker** packages the project into a reproducible environment.
3. **Flask app** serves the trained model locally for real-time predictions.
4. **Kubeflow pipeline** defines the modular workflow (data → model training) for future scalability to Kubernetes.

---

## 🧠 Key Learnings & Future Improvements

* Learned how to integrate **experiment tracking**, **containerization**, and **workflow design** into an ML lifecycle.
* Developed a strong understanding of MLOps tooling even though the final deployment was local.

* Future scope includes:

  * Deploying the Flask app on **Minikube** or **GKE** with Service & Deployment YAMLs.
  * Adding **CI/CD automation** for versioned pipeline execution.
  * Improving data quality for better model performance.

