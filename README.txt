# 💰 Salary Predictor Web Application

A Machine Learning web application built with **Flask** and **Scikit-Learn** that predicts employee salaries based on demographic and professional data.

This project demonstrates a full Data Science pipeline: from data cleaning and preprocessing to model training and web deployment.

## 🚀 Features
* **Machine Learning Pipeline:** Uses `Scikit-Learn` pipelines to handle missing values (Imputation) and encode categorical data (One-Hot Encoding).
* **Model:** Random Forest Regressor for accurate numerical predictions.
* **Web Interface:** A responsive and clean UI built with **Bootstrap 5**.
* **Dynamic Dropdowns (Bonus):** The "Job Title" dropdown is automatically populated from the dataset, ensuring valid inputs.
* **Input Validation:** Restricts inputs to integers for Age and Experience.

## 📂 Project Structure
```text
salary-predictor-flask/
│
├── model/                  # Contains the trained model (salary_model.pkl)
├── templates/              # HTML templates
│   └── index.html          # Main form and result page
├── app.py                  # Flask application entry point
├── train_model.py          # Script to clean data and train the model
├── salarydataset.csv       # Source dataset
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation

🛠️ Installation & Setup

    Clone the repository:
    Bash

git clone [https://github.com/YOUR_USERNAME/salary-predictor-flask.git](https://github.com/YOUR_USERNAME/salary-predictor-flask.git)
cd salary-predictor-flask

Install dependencies:
Bash

pip install -r requirements.txt

Train the model (Optional): The repository includes a pre-trained model, but you can retrain it:
Bash

python train_model.py

Output: MAE and R2 Score will be displayed in the console.

Run the application:
Bash

python app.py

Access the App: Open your browser and go to: http://127.0.0.1:5000


🧠 Reflection (Mandatory)

1. What feature influences salary the most? Based on the Random Forest model analysis, Years of Experience and Job Title are the most significant predictors. Senior roles (e.g., "Director", "Manager") combined with high experience yield the highest salary predictions, outweighing demographic factors like Age or Gender.

2. What limitation does your model have? The model is strictly bound to the Job Titles present in the training dataset (salarydataset.csv). If a user has a job title that does not exist in the CSV (e.g., "AI Specialist"), the model might not predict it accurately, although the current implementation handles unknown categories gracefully to prevent crashes.

3. What would you improve with more time?

    Cross-Validation: Implement K-Fold Cross-Validation to ensure the model isn't overfitting.

    Hyperparameter Tuning: Use GridSearch to find the optimal number of trees for the Random Forest.

    More Data: Incorporate a larger dataset with more diverse job titles to generalize better.

👤 Author

Name: BRYAN ARIEL MORETA VELIZ Tech Stack: Python, Flask, Pandas, Scikit-Learn, HTML/Bootstrap