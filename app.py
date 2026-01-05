from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Cargar modelo
model = joblib.load('model/salary_model.pkl')

# Cargar lista de trabajos para el Dropdown
df_jobs = pd.read_csv('salarydataset.csv')
df_jobs.columns = df_jobs.columns.str.strip()
unique_jobs = sorted(df_jobs['Job Title'].dropna().unique())

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    inputs = {}
    
    if request.method == 'POST':
        try:
            # --- CAMBIO AQUÍ: Usamos int() en lugar de float() ---
            age = int(request.form['age'])
            experience = int(request.form['experience'])
            
            gender = request.form['gender']
            education = request.form['education']
            job_title = request.form['job_title']
            
            inputs = {
                'Age': age,
                'Gender': gender,
                'Education Level': education,
                'Job Title': job_title,
                'Years of Experience': experience
            }
            
            # Crear DataFrame
            data_df = pd.DataFrame([inputs])
            
            # Predecir
            pred_val = model.predict(data_df)[0]
            prediction = f"${pred_val:,.2f}"
            
        except Exception as e:
            prediction = f"Error: {str(e)}"

    return render_template('index.html', prediction=prediction, inputs=inputs, jobs=unique_jobs)

if __name__ == '__main__':
    app.run(debug=True)