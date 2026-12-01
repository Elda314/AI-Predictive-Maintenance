# AI-Based Predictive Maintenance System for Industrial Equipment 

Project Overview 

This project develops an AI-based predictive maintenance application that uses machine learning to identify potential industrial equipment failures.

The current implemetation uses simulated operating measurements associated with an industrail milling machine and serves as proff of concept for machine failure prediction.

The application analyzes equipment sensor measurements and generates failure predictions using a trained Random Forest classifier. An interactive Gradio interface allows users to enter operating conditions and receive a model-generated failure of probability and classification. 

Dataset 

Dataset: AI4I 2020 Predictive Maintenance Dataset 
Source: UCI Machine Learning Repository 

The dataset contains 10,000 simulated industrial equipment observations. 

The model uses six input features: 

Machine type 

Air temperature 

Process temperature 

Rotational speed 

Torque 

Tool wear 

The target variable indicates whether machine failure occurred. 

Technologies Used 

Python 

Google Colab 

pandas and NumPy 

scikit-learn 

Random Forest Classifier 

joblib 

Gradio 

Machine Learning Methodology 

The dataset was divided into training and testing sets using an 80/20 stratified split. 

A Random Forest classifier with 100 decision trees and balanced class weights was trained to predict machine failures. 

A separate validation subset was used to evaluate different classification thresholds. A threshold of 0.40 was selected based on the highest F1-score among the evaluated thresholds. 

Model Performance 

The final model achieved the following results on the held-out testing dataset: 

Metric, Result 

Accuracy, 98.30% 

Precision, 84.00% 

Recall, 61.76% 

F1-score, 71.19% 

The adjusted model correctly identified 42 of 68 machine failures. However, it missed 26 failures and produced eight false-positive predictions. 

Application Features 

The Gradio interface allows users to: 

Enter equipment sensor measurements. 

Generate machine failure predictions. 

View the estimated failure probability. 

Identify potential failures using the selected classification threshold. 

View a visual probability indicator. 

Running the Application 

Download or clone this repository. 

Install the required libraries: 

pip install -r requirements.txt 

Ensure app.py, predictive_maintenance_model.pkl, and classification_threshold.pkl are in the same directory. 

Launch the application: 

python app.py 

Open the local Gradio address displayed in the terminal. 

The application can also be demonstrated through the Google Colab notebook included in this repository. 

Limitations 

The dataset contains simulated equipment measurements rather than observations collected from physical industrial machinery. 

Although the model achieves high overall accuracy, its failure to recall remains limited. Predictions should therefore be treated as educational demonstrations rather than reliable industrial maintenance decisions. 

Future Improvements 

Potential extensions include testing additional machine learning algorithms, processing larger datasets in batches, and evaluating the model with real-world equipment measurements. 

Project Documentation 

The repository contains notebooks, application codes, saved model files, and dependency information. Detailed project documentation and a video walkthrough are provided separately as part of the course submission. 
