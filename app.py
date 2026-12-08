import gradio as gr
import pandas as pd
import joblib
from pathlib import Path

# Locate the saved model files
BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(
    BASE_DIR / "predictive_maintenance_model.pkl"
)
threshold = joblib.load(
    BASE_DIR / "classification_threshold.pkl"
)

# Predict equipment failure
def predict_failure(machine_type, air_temp, process_temp,
                    speed, torque, tool_wear):

    input_data = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature": air_temp,
        "Process temperature": process_temp,
        "Rotational speed": speed,
        "Torque": torque,
        "Tool wear": tool_wear
    }])

    probability = float(
        model.predict_proba(input_data)[0, 1]
    )

    percentage = probability * 100

    if probability >= threshold:
        prediction = "Potential Machine Failure Detected"
        color = "#dc2626"
    else:
        prediction = "No Machine Failure Predicted"
        color = "#16a34a"

    result = f"""
    <div style="padding:20px; border:1px solid #ddd;
                border-radius:12px;">
        <h3>{prediction}</h3>
        <h2>{percentage:.2f}%</h2>
        <div style="background:#e5e7eb;
                    border-radius:10px;
                    height:20px;overflow:hidden;">
            <div style="background:{color};
                        width:{percentage:.2f}%;
                        height:20px;"></div>
        </div>
        <p>Classification threshold: {threshold * 100:.0f}%</p>
    </div>
    """

    return result


# Build the Gradio interface
demo = gr.Interface(
    fn=predict_failure,

    inputs=[
        gr.Dropdown(
            choices=[
                ("Low Quality (L)", "L"),
                ("Medium Quality (M)", "M"),
                ("High Quality (H)", "H")
            ],
            value="M",
            label="Product Quality Category"
        ),
        gr.Number(value=298.0, label="Air Temperature (K)"),
        gr.Number(value=308.0, label="Process Temperature (K)"),
        gr.Number(value=1500, label="Rotational Speed (RPM)"),
        gr.Number(value=40.0, label="Torque (Nm)"),
        gr.Number(value=0, label="Tool Wear (minutes)")
    ],

    outputs=gr.HTML(label="Prediction Results"),

    title="AI Predictive Maintenance System",

    description=(
        "Predict potential industrial equipment failure "
        "using a trained Random Forest classifier."
    )
)


if __name__ == "__main__":
    demo.launch()
