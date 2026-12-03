# Employee Salary Predictor

A Streamlit web application that predicts whether an employee's salary level is above or below ₹50K based on age, education level, and weekly working hours.

## Features

- Interactive sliders for Age, Education Level, and Hours per Week
- Instant salary level prediction using a pre-trained scikit-learn model (`salary_model.pkl`)
- Clean, responsive Streamlit UI

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. (Optional) Retrain the model:
   ```bash
   python train_model.py
   ```

3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```
