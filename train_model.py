# train_model.py
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier
import joblib

# Your disease-symptom database


diseaseDB = [
{"name": "Flu", "symptoms": ["fever", "cough", "fatigue", "headache", "chills"], "description": ["Common viral infection causing fever, fatigue, cough, and body aches."]},
{"name": "Common Cold", "symptoms": ["cough", "runny-nose", "sore-throat", "sneezing", "congestion"], "description": ["Mild viral infection affecting the nose and throat."]},
{"name": "Migraine", "symptoms": ["headache", "nausea", "vomiting", "fatigue", "sensitivity-to-light"], "description": ["Severe headache often accompanied by nausea and sensitivity to light."]},
{"name": "Allergy", "symptoms": ["runny-nose", "sneezing", "itching", "rash", "congestion"], "description": ["Reaction to allergens like pollen, dust, or pet dander."]},
{"name": "COVID-19", "symptoms": ["fever", "cough", "fatigue", "shortness-of-breath", "loss-of-appetite"], "description": ["Viral respiratory illness causing fever, fatigue, and breathing issues."]},
{"name": "Pneumonia", "symptoms": ["fever", "cough", "chest-pain", "shortness-of-breath", "chills"], "description": ["Infection inflaming air sacs in one or both lungs."]},
{"name": "Asthma", "symptoms": ["wheezing", "shortness-of-breath", "chest-pain", "cough"], "description": ["Condition in which airways narrow and swell, causing breathing difficulty."]},
{"name": "Bronchitis", "symptoms": ["cough", "chest-pain", "fatigue", "sore-throat"], "description": ["Inflammation of the bronchial tubes leading to persistent cough."]},
{"name": "Gastroenteritis", "symptoms": ["nausea", "vomiting", "diarrhea", "abdominal-pain", "fatigue"], "description": ["Stomach flu causing vomiting, diarrhea, and abdominal cramps."]},
{"name": "Food Poisoning", "symptoms": ["nausea", "vomiting", "diarrhea", "stomach-cramps", "fever"], "description": ["Illness caused by consuming contaminated food or water."]},
{"name": "Acid Reflux (GERD)", "symptoms": ["heartburn", "chest-pain", "bloating", "loss-of-appetite"], "description": ["Digestive disorder causing acid to flow back into the esophagus."]},
{"name": "Constipation", "symptoms": ["constipation", "bloating", "abdominal-pain"], "description": ["Difficulty in passing stool, often due to diet or dehydration."]},
{"name": "Diabetes", "symptoms": ["fatigue", "weakness", "frequent-urination", "loss-of-appetite"], "description": ["Metabolic disorder leading to high blood sugar levels."]},
{"name": "Anemia", "symptoms": ["fatigue", "weakness", "pale-skin", "dizziness"], "description": ["Lack of healthy red blood cells causing fatigue and weakness."]},
{"name": "Heat Stroke", "symptoms": ["fever", "confusion", "weakness", "dizziness", "cold-sweats"], "description": ["Condition caused by overheating, leading to confusion and high fever."]},
{"name": "Meningitis", "symptoms": ["fever", "headache", "confusion", "nausea", "stiff-neck"], "description": ["Inflammation of membranes surrounding the brain and spinal cord."]},
{"name": "Epilepsy", "symptoms": ["seizures", "confusion", "memory-loss", "numbness"], "description": ["Neurological disorder marked by recurrent seizures."]},
{"name": "Stroke", "symptoms": ["numbness", "speech-difficulty", "weakness", "balance-problems", "confusion"], "description": ["Condition caused by interrupted blood flow to the brain."]},
{"name": "Parkinson’s Disease", "symptoms": ["tremors", "balance-problems", "speech-difficulty", "fatigue"], "description": ["Neurodegenerative disorder affecting movement and coordination."]},
{"name": "Dermatitis", "symptoms": ["itching", "rash", "swelling", "redness"], "description": ["Inflammatory skin condition causing itching and rash."]},
{"name": "Jaundice", "symptoms": ["yellow-skin", "fatigue", "loss-of-appetite", "weakness"], "description": ["Condition where skin turns yellow due to liver dysfunction."]},
{"name": "Malaria", "symptoms": ["fever", "chills", "sweating", "headache", "nausea"], "description": ["Parasitic disease spread by mosquitoes causing fever and chills."]},
{"name": "Tuberculosis (TB)", "symptoms": ["cough", "chest-pain", "fever", "night-sweats"], "description": ["Serious bacterial infection affecting the lungs."]},
{"name": "Dehydration", "symptoms": ["weakness", "dizziness", "fatigue", "dry-mouth"], "description": ["Occurs when the body loses more fluids than it takes in."]},
{"name": "Anxiety Disorder", "symptoms": ["fatigue", "dizziness", "confusion", "weakness"], "description": ["Mental health condition causing excessive worry and restlessness."]},
{"name": "Skin Infection", "symptoms": ["swelling", "rash", "itching", "pain"], "description": ["Bacterial or fungal infection affecting the skin surface."]},
{"name": "Sinusitis", "symptoms": ["congestion", "headache", "runny-nose", "facial-pain"], "description": ["Inflammation of the sinuses causing pain and congestion."]},
{"name": "Liver Disease", "symptoms": ["yellow-skin", "fatigue", "nausea", "abdominal-pain"], "description": ["Chronic liver condition causing yellow skin and digestive issues."]},
{"name": "Dengue Fever", "symptoms": ["fever", "headache", "rash", "fatigue", "pain-behind-eyes"], "description": ["Mosquito-borne viral infection causing high fever and rash."]},
{"name": "Typhoid Fever", "symptoms": ["fever", "abdominal-pain", "weakness", "loss-of-appetite"], "description": ["Bacterial infection causing prolonged fever and digestive issues."]}
]



df = pd.DataFrame(diseaseDB)

# Encode symptoms
mlb = MultiLabelBinarizer()
X = mlb.fit_transform(df['symptoms'])
y = df['name']

# Train RandomForest
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)

# Save model & encoder
joblib.dump(model, "model.pkl")
joblib.dump(mlb, "symptoms_encoder.pkl")

print("Model and encoder saved!")
