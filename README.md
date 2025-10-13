# 🧬 Colorectal Cancer Patient Survival Prediction using MLflow, DagsHub, Minikube, Kubernetes & Kubeflow

An **end-to-end MLOps project** that predicts whether a colorectal cancer patient would survive post-diagnosis based on clinical and lifestyle factors.
The project combines **Machine Learning modeling** with a **Kubernetes-based MLOps pipeline**, integrating tools like **MLflow**, **DagsHub**, **Docker**, **Minikube**, and **Kubeflow Pipelines**.

🎥 **Project Walkthrough:** [Watch on Vimeo](https://vimeo.com/1123597991)
---

## 🎯 Project Overview

This was a **classification problem** where the goal was to predict **patient survival (Yes/No)**.
The project was divided into two major parts:

1. **ML Modeling and user application** – building and evaluating a predictive model and making a flask based application.
2. **MLOps Pipeline Development** – automating and orchestrating the ML workflow using cloud-native tools.

---

## 🧪 1. Experiment Tracking – MLflow + DagsHub

Instead of tracking experiments locally, MLflow was integrated with **DagsHub** to enable:

* Cloud-based logging of metrics, parameters, and model artifacts.
* Version control and collaboration through Git.
* Easy experiment comparison and visualization directly on DagsHub.
  
---

## 🐳 2. Containerization with Docker & DockerHub

After building the ML model, the entire project was **containerized** using Docker:

* A custom **Dockerfile** included all dependencies, source code, and scripts.
* The image was pushed to **DockerHub**.
* This same image was later used in Kubeflow pipeline components for reproducible execution.

---

## ☸️ 3. Kubernetes Cluster with Minikube

To simulate a production-like Kubernetes environment locally:

* A **single-node Kubernetes cluster** was set up using **Minikube**.
* This allowed testing and deploying containerized ML workloads without cloud costs.
* It also provided hands-on experience with Pods, Deployments, and Services in Kubernetes.

---

## ⚙️ 4. Workflow Orchestration with Kubeflow Pipelines

With Kubernetes running on Minikube, **Kubeflow Pipelines** was deployed to orchestrate the end-to-end ML workflow.

The pipeline consisted of two main components:

1. **Data Processing Component** – handled preprocessing, cleaning, and feature engineering.
2. **Model Training Component** – performed model training and evaluation.

Both components used the same Docker image from DockerHub.
Execution flow was fully automated with **caching**, **dependency management**, and **containerized reproducibility**.

---

## 📊 5. Dataset & Feature Engineering

* **Dataset Source:** Kaggle (synthetic dataset representing colorectal cancer patients).
* **Target Variable:** Binary (Patient Survived / Did Not Survive).
* **Feature Selection Techniques:**

  * **Chi-Square Test** – for categorical predictors.
  * **ANOVA (Analysis of Variance)** – for continuous predictors.
Selected features included:

`['Treatment_Type', 'Survival_5_years', 'Alcohol_Consumption', 'Physical_Activity', 'Urban_or_Rural', 'Diabetes', 'Tumor_Size_mm', 'Incidence_Rate_per_100K', 'Healthcare_Costs']`


## 🤖 6. Model Training & Evaluation

* **Algorithm:** `GradientBoostingClassifier`
* **Hyperparameter Tuning:** `RandomizedSearchCV`
* **Evaluation Metric:** ROC-AUC Score (~0.4971), Acccuracy: 0.59, Precision: 0.55

Although the performance was modest due to the dataset’s synthetic nature and class imbalance which even with SMOTE was unable to improve,
the primary goal was to **demonstrate a full MLOps pipeline**, not model optimization.

---

## ✅ Tools & Technologies Used

| Category             | Tools / Frameworks                                                           |
| -------------------- | ---------------------------------------------------------------------------- |
| **Machine Learning** | Scikit-learn, Gradient Boosting, Chi-Square, ANOVA                           |
| **MLOps**            | MLflow, DagsHub, Docker, DockerHub, Minikube, Kubernetes, Kubeflow Pipelines |
| **Languages**        | Python                                                                       |
| **Data Source**      | Kaggle (Colorectal Cancer Dataset)                                           |
| **Flask**      | Web Application Framework                                          |

---

## 🚀 How It Works (High-Level)

1. **MLflow + DagsHub** track experiments and store artifacts online.
2. **Docker** packages the project into a reusable image.
3. **Minikube** hosts a local Kubernetes cluster.
4. **Kubeflow Pipelines** orchestrate the full ML lifecycle:
   *Data Preprocessing → Model Training → Tracking & Logging.*

---

## 🧠 Future Improvements

* Experiment with deeper models or ensemble stacking.
* Integrate **CI/CD** automation for pipeline updates.
