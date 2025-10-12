# 🎵 Emotion Regulation & Music Recommendation App

## Project Overview
This project is an AI-powered web application that detects human emotions from images and recommends or plays music to regulate the detected emotions**. It uses **Visual Transformers (ViT) for emotion detection and Spotify playlists for music recommendation.


## Features
- Detect emotions from facial images: **Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise**
- Recommend music based on the detected emotion
- Regulate user emotions by suggesting uplifting or calming playlists
- User-friendly web interface built using Streamlit


## Dataset
- **FER-2013 dataset** is used for training the emotion recognition model
- Contains labeled facial images across seven emotions


## Technology Stack
- **Python 3.10**
- **PyTorch** and **Transformers (ViT)** for emotion recognition
- **Streamlit** for web app interface
- **Spotify API** for music recommendation
- **PIL / OpenCV** for image processing

---

## Home Page:

![alt text](webpage/Home.png)

## Emotion Page:

![alt text](webpage/Emotion.png)

## Recommendation Page:
![alt text](webpage/Recommendation.png)

## Regulation Page:
![alt text](webpage/Regulation.png)

## Installation
### 1. Clone the repository:
   ```
   git clone 'https://githubcomBharathraj2006Emotion-Aware-Music-Recommendation.git'
   cd Emotion-Regulation-App
   ```
### Create a virtual environment:

```
python3 -m venv emo_env
source emo_env/bin/activate
```

### Install dependencies:

```
pip install -r requirements.txt
```

### Run the app:

```
streamlit run app.py
```