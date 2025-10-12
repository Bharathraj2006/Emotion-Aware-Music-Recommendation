import streamlit as st
import torch
from torchvision import transforms
from transformers import ViTForImageClassification, AutoFeatureExtractor
from PIL import Image
import random

st.set_page_config(page_title="🎵 Emotion Regulation App", layout="wide")
st.title("🎵 Emotion Regulation & Music Recommendation App")
st.markdown("<hr>", unsafe_allow_html=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
st.write(f"Running on device: {device}")

save_path = "/AI_projects/emotion regulation/vit_emotion"

@st.cache_resource
def load_model():
    model = ViTForImageClassification.from_pretrained(save_path, torch_dtype=torch.float32, device_map=device)
    model.to(device)
    model.eval()
    return model

model = load_model()
feature_extractor = AutoFeatureExtractor.from_pretrained("google/vit-base-patch16-224")

emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Lambda(lambda img: img.convert("RGB")),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=getattr(feature_extractor, "image_mean", [0.5, 0.5, 0.5]),
        std=getattr(feature_extractor, "image_std", [0.5, 0.5, 0.5])
    )
])


spotify_playlists = {
    "Angry": ["3p8ejB7BscAVmEdyK7AtXx?si=4W4YcAwdSjGGg6ao2xRhaw"],
    "Disgust": ["0sjIPFTsahEsk9m48DF70z?si=sO7dxbalR8W6JEAF9l96BA"],
    "Fear": ["2I2ZR2LfFHmpOc9Riji5N6?si=ksJp1U2cREW0bzEG5n_t8g"],
    "Happy": ["37i9dQZF1DX2x1COalpsUi?si=gIhB-hNjS1aoOgV45-3DYQ"],
    "Neutral": ["0sjIPFTsahEsk9m48DF70z?si=sO7dxbalR8W6JEAF9l96BA"],
    "Sad": ["37i9dQZF1DX3bcfiyW6qms?si=JIa0NgpWS3KMViVu24gpBw"],
    "Surprise": ["37i9dQZF1DX2x1COalpsUi?si=gIhB-hNjS1aoOgV45-3DYQ"]
}

if "uploaded_image" not in st.session_state:
    st.session_state.uploaded_image = None
if "detected_emotion" not in st.session_state:
    st.session_state.detected_emotion = None


if st.session_state.uploaded_image is None:
    st.subheader("📷 Upload an Image to Detect Emotion")
    uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    if uploaded_file:
        img = Image.open(uploaded_file)
        st.session_state.uploaded_image = img.copy()
        st.rerun()


if st.session_state.uploaded_image is not None and st.session_state.detected_emotion is None:
    st.subheader("🖼 Your Uploaded Image")
    display_img = st.session_state.uploaded_image.copy()
    display_img.thumbnail((400, 400))
    st.image(display_img, use_column_width=False)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🧠 Detect Emotion", key="detect_button"):
        input_tensor = transform(st.session_state.uploaded_image).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(pixel_values=input_tensor)
            preds = torch.argmax(outputs.logits, dim=-1).item()
        st.session_state.detected_emotion = emotion_labels[preds]
        st.rerun()


if st.session_state.detected_emotion:
    st.success(f"Detected Emotion: **{st.session_state.detected_emotion}**")
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])


    with col1:
        st.subheader("🎵 Recommend Music")
        if st.button("▶ Play Recommendation", key="recommend"):
            playlist_id = random.choice(spotify_playlists[st.session_state.detected_emotion])
            st.markdown(
                f"""
                <div style="display:flex; justify-content:center;">
                <iframe src="https://open.spotify.com/embed/playlist/{playlist_id}"
                    width="350" height="380" frameborder="0" allowtransparency="true" allow="encrypted-media"></iframe>
                </div>
                """,
                unsafe_allow_html=True
            )

    with col2:
        st.subheader("🎵 Regulate Emotion")
        if st.button("▶ Play Regulation Music", key="regulate"):
            regulate_map = {
                "Angry": "Happy",     
                "Disgust": "Neutral",  
                "Fear": "Neutral",    
                "Sad": "Happy",        
                "Neutral": "Happy",    
                "Happy": "Happy",      
                "Surprise": "Neutral"  
            }
            target_emotion = regulate_map.get(st.session_state.detected_emotion, st.session_state.detected_emotion)
            playlist_id = random.choice(spotify_playlists.get(target_emotion, spotify_playlists["Neutral"]))
            
            st.markdown(
                f"""
                <div style="display:flex; justify-content:center;">
                <iframe src="https://open.spotify.com/embed/playlist/{playlist_id}"
                    width="350" height="380" frameborder="0" allowtransparency="true" allow="encrypted-media"></iframe>
                </div>
                """,
                unsafe_allow_html=True
            )
            st.info(f"Playing music to regulate **{st.session_state.detected_emotion}** emotion")
