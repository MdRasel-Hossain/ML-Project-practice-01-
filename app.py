import gradio as gr
import pandas as pd
import numpy as np
import pickle

#Load the model
with open('student_rf_pipeline.pkl', 'rb') as file:
    model = pickle.load(file)

# main logic
def predict_gpa(gender, age, address, famsize, Pstatus, F_edu, M_edu, M_job, F_job, relationship, smoker, tution_fee, timr_friend, ssc_result):
    input_df = pd.DataFrame([[
        gender, age, address, famsize, Pstatus, F_edu, M_edu, M_job, F_job, relationship, smoker, tution_fee, timr_friend, ssc_result]], columns=['gender', 'age', 'address', 'famsize', 'Pstatus', 'F_edu', 'M_edu', 'M_job', 'F_job', 'relationship', 'smoker', 'tution_fee', 'time_friend', 'ssc_result'])
    prediction = model.predict(input_df)[0]
    # clipping
    return f'Predicted HSC Result: {np.clip(prediction, 0, 5):.2f}'

inputs = [
    gr.Radio(["M", "F"], label="Gender"),
    gr.Number(label="Age", value=18),
    gr.Radio(["Urban", "Rural"], label="Address"),
    gr.Radio(["GT3", "LE3"], label="Family Size"),
    gr.Radio(["Together", "Apart"], label="Parent Status"),
    gr.Slider(0, 4, step=1, label="Mother's Edu"),
    gr.Slider(0, 4, step=1, label="Father's Edu"),
    gr.Dropdown(["At_home", "Health", "Other", "Services", "Teacher"], label="Mother's Job"),
    gr.Dropdown(["Teacher", "Other", "Services", "Health", "Business", "Farmer"], label="Father's Job"),
    gr.Radio(["Yes", "No"], label="Relationship"),
    gr.Radio(["Yes", "No"], label="Smoker"),
    gr.Number(label="Tuition Fee"),
    gr.Slider(1, 5, step=1, label="Time with Friends"),
    gr.Number(label="SSC Result (GPA)")
]

app = gr.Interface(
    fn=predict_gpa,
      inputs=inputs,
        outputs="text", 
        title="HSC Predictor")

app.launch()