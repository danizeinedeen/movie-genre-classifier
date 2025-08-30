import gradio as gr
import torch
import numpy as np
import joblib
from src.model import MovieGenreNN

# Load artifacts
vectorizer = joblib.load("vectorizer.pkl")
mlb = joblib.load("mlb.pkl")

input_size = len(vectorizer.get_feature_names_out())
output_size = len(mlb.classes_)
model = MovieGenreNN(input_size, 128, output_size)
model.load_state_dict(torch.load("movie_genre_model.pth"))
model.eval()

def predict_genres(overview):
    features = vectorizer.transform([overview]).toarray()
    features_tensor = torch.tensor(features, dtype=torch.float32)
    with torch.no_grad():
        outputs = model(features_tensor)
    probs = outputs.numpy()[0]

    threshold = 0.5
    predicted = [mlb.classes_[i] for i, p in enumerate(probs) if p >= threshold]
    if not predicted:
        predicted = ["Unknown / No strong match"]
    return ", ".join(predicted)

iface = gr.Interface(
    fn=predict_genres,
    inputs=gr.Textbox(lines=4, placeholder="Enter a movie plot..."),
    outputs="text",
    title="🎬 Movie Genre Classifier",
    description="Enter a movie description, and the AI will predict its genres!"
)

if __name__ == "__main__":
    iface.launch(share=True)
