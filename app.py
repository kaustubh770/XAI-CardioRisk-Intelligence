import io
import torch
import os
from PIL import Image
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from torchvision import models, transforms

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained ResNet model
model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, 4)

# Error handling for missing model file
if os.path.exists("ecg_resnet18.pth"):
    model.load_state_dict(torch.load("ecg_resnet18.pth", map_location="cpu"))
    model.eval()
else:
    print("ERROR: ecg_resnet18.pth not found! Ensure the file is in the project directory.")

classes = ["abnormal", "history_of_mi", "myocardial_patient", "normal"]

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Data Dictionaries
explanations = {
    "normal": "1. The ECG waveform appears normal and heart rhythm is regular.\n2. Electrical signals are traveling properly.\n3. No abnormal ST segment detected.\n4. Healthy blood circulation.\n5. No immediate risk signs.",
    "abnormal": "1. ECG indicates irregular electrical activity.\n2. Heart rhythm disturbances detected.\n3. Abnormal QRS complexes may appear.\n4. Possible symptoms: palpitations or dizziness.\n5. Cardiologist evaluation recommended.",
    "history_of_mi": "1. Signs of a previous myocardial infarction.\n2. Abnormal Q waves suggest past damage.\n3. Reduced pumping efficiency possible.\n4. Increased risk of future events.\n5. Monitoring and lifestyle management required.",
    "myocardial_patient": "1. Pattern suggests ongoing myocardial infarction.\n2. Blood supply may be blocked.\n3. Oxygen deficiency damaging tissue.\n4. Symptoms: chest pain, sweating.\n5. IMMEDIATE medical attention required."
}

diet = {
    "normal": "Fresh fruits, green vegetables, whole grains, and healthy fats. Avoid processed sugars.",
    "abnormal": "Potassium-rich foods (bananas). Reduce sodium. Avoid caffeine and energy drinks.",
    "history_of_mi": "Omega-3 (fish, walnuts), antioxidant fruits, low cholesterol, and high fiber.",
    "myocardial_patient": "Strict low-salt cardiac diet. Avoid saturated fats. Small, balanced meals."
}

exercise = {
    "normal": "Brisk walking (30 mins), cycling, or swimming. Yoga for stress management.",
    "abnormal": "Light walking and stretching only. Avoid intense activity until cleared by a doctor.",
    "history_of_mi": "Cardiac rehab programs. Slow walking under supervision. Relaxation techniques.",
    "myocardial_patient": "Exercise only after specialist approval. Supervised light walking only."
}

medicine = {
    "normal": "Usually none. Multivitamins or Omega-3 may be suggested for general health.",
    "abnormal": "Beta blockers or Calcium channel blockers as prescribed by a doctor.",
    "history_of_mi": "Aspirin, Statins, or ACE inhibitors. Adherence to prescription is vital.",
    "myocardial_patient": "Emergency meds (Aspirin, Nitroglycerin). Immediate hospital supervision."
}

risk_levels = {
    "normal": "Low",
    "abnormal": "Medium",
    "history_of_mi": "Medium",
    "myocardial_patient": "High"
}


# Fix for 404: Route to serve the HTML file
@app.get("/", response_class=HTMLResponse)
async def read_index():
    try:
        with open("index.html", "r") as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>index.html not found in directory</h1>"


@app.post("/predict")
async def predict(file: UploadFile):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        img_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = model(img_tensor)
            probs = torch.nn.functional.softmax(output, dim=1)
            confidence, pred = torch.max(probs, 1)

        prediction = classes[pred.item()]

        return {
            "prediction": prediction,
            "confidence": round(confidence.item() * 100, 2),
            "risk_level": risk_levels[prediction],
            "explanation": explanations[prediction],
            "diet": diet[prediction],
            "exercise": exercise[prediction],
            "medicine": medicine[prediction]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))