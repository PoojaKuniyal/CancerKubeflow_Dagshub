import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_selection import SelectKBest, chi2, f_classif
from src.logger import get_logger
from src.custom_exception import CustomException
from config.paths_config import *

logger = get_logger(__name__)

class DataProcessing:
    def __init__(self, input_path, output_path):
        self.input_path = input_path
        self.output_path = output_path
        
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.df = None # reading and saving the csv 
        self.X = None
        self.y = None
        self.selected_features = []

        os.makedirs(output_path, exist_ok=True)
        logger.info("Data Processing initialized...")

    def load_data(self):
        try:
            self.df = pd.read_csv(self.input_path)
            logger.info("Data loaded successfully...")

        except Exception as e:
            logger.error(f"Error while loading data {e}")
            raise CustomException("failed to load data")
        
    def preprocess_data(self):
        try:
            self.df = self.df.drop(columns=['Patient_ID'], axis=1)
            self.X = self.df.drop(columns=['Survival_Prediction'])
            self.y = self.df.Survival_Prediction

            categorical_cols = self.X.select_dtypes(include=['object']).columns

            for col in categorical_cols:
                le = LabelEncoder()
                self.X[col] = le.fit_transform(self.X[col])
                self.label_encoders[col] = le 

            logger.info("Basic processing done")
        except Exception as e:
            logger.error(f"Error while preprocessing data {e}")
            raise CustomException("Failed to preprocess data")
                                
    def feature_selection(self):
        try:
            X_train,_ ,y_train,_ = train_test_split(self.X,self.y,test_size=0.2, random_state=57)

            # 1. Identify Categorical Features (where Chi-Square applies)
            categorical_features = ['Country', 'Gender', 'Cancer_Stage', 'Family_History',
                'Smoking_History', 'Alcohol_Consumption', 'Obesity_BMI', 'Diet_Risk',
                'Physical_Activity', 'Diabetes', 'Inflammatory_Bowel_Disease',
                'Genetic_Mutation', 'Screening_History', 'Early_Detection',
                'Treatment_Type', 'Survival_5_years', 'Mortality', 'Urban_or_Rural',
                'Economic_Classification', 'Healthcare_Access', 'Insurance_Status']


            # 2. Identify Continuous Features (where ANOVA applies)
            continuous_features = ['Age', 'Tumor_Size_mm', 'Healthcare_Costs', 'Incidence_Rate_per_100K',
                'Mortality_Rate_per_100K']
            
            X_cat = X_train[categorical_features]
            chi2_selector = SelectKBest(score_func=chi2, k='all')
            chi2_selector.fit(X_cat,y_train)

            chi2_scores = pd.DataFrame({
            'Features' : X_cat.columns,
            'Chi2_Score': chi2_selector.scores_
                }).sort_values(by='Chi2_Score', ascending=False)
            
            

            # Select only the continuous data
            X_cont = X_train[continuous_features]

            # Apply ANOVA F-test
            anova_selector = SelectKBest(score_func=f_classif, k='all')
            anova_selector.fit(X_cont, y_train)

            anova_scores = pd.DataFrame({
                'Features' : X_cont.columns,
                'Anova_Score': anova_selector.scores_
            }).sort_values(by='Anova_Score', ascending=False)

            top_features = chi2_scores.head(6)["Features"].tolist() + anova_scores.head(3)["Features"].tolist()
            self.selected_features = top_features
            logger.info(f"Selected Features are : {self.selected_features}")

            self.X = self.X[self.selected_features]

            logger.info("Feature selection Done...")

        except Exception as e:
            logger.error(f"Feature selection failed {e}")
            raise CustomException("Error while feature selection", e)
        
    
    def split_and_scale_data(self):
        try:
            X_train,X_test,y_train,y_test = train_test_split(self.X,self.y, test_size=0.2, random_state=42, stratify=self.y)

            X_train = self.scaler.fit_transform(X_train)
            X_test = self.scaler.transform(X_test)

            logger.info("Splitting and scaling done..")

            return X_train,X_test,y_train,y_test
        
        except Exception as e:
            logger.error(f"Error while splitting and scaling {e}")
            raise CustomException("Failed to split and scale data",e)
    
    def save_data_and_scalar(self,X_train,X_test,y_train,y_test):
        try:
            joblib.dump(X_train,os.path.join(self.output_path,"X_train.pkl"))
            joblib.dump(X_test, os.path.join(self.output_path, "X_test.pkl"))
            joblib.dump(y_train, os.path.join(self.output_path,"y_train.pkl"))
            joblib.dump(y_test, os.path.join(self.output_path,"y_test.pkl"))

            joblib.dump(self.scaler, os.path.join(self.output_path,"scaler.pkl"))

            # save only encoders for selected features inorder to use them during inference
            for col in self.selected_features:
                if col in self.label_encoders:
                  joblib.dump(
                      self.label_encoders[col],
                      os.path.join(self.output_path, f"{col}_label_encoder.pkl")
                  )  

            logger.info("All the saving done...")

        except Exception as e:
            logger.error(f"Error while saving data {e}")
            raise CustomException("Failed to save data")
        
    def run(self):
        self.load_data()
        self.preprocess_data()
        self.feature_selection()
        X_train,X_test,y_train,y_test= self.split_and_scale_data()
        self.save_data_and_scalar(X_train,X_test,y_train,y_test)

        logger.info("Data processing pipleline executed successfully...")

if __name__ == "__main__":
    input_path = INPUT_PATH
    output_path = OUTPUT_PATH

    processor = DataProcessing(INPUT_PATH, OUTPUT_PATH)
    processor.run()