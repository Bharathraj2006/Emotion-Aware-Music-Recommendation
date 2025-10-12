import cv2
import torch
from torchvision import transforms
from transformers import ViTForImageClassification, ViTImageProcessor
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
save_path = "/AI_projects/emotion regulation/vit_emotion"  # Path to your saved ViT model folder

model = ViTForImageClassification.from_pretrained(
    save_path,
    dtype=torch.float32,       
    device_map=device
)
model.to(device)
model.eval()


processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")

emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.Lambda(lambda img: img.convert("RGB")),
    transforms.ToTensor(),
    transforms.Normalize(mean=processor.image_mean, std=processor.image_std)
])

image_path = "emotion2.jpg" 
image_cv = cv2.imread(image_path)
if image_cv is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

gray = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

for (x, y, w, h) in faces:
    face_img = image_cv[y:y+h, x:x+w]
    face_pil = Image.fromarray(cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB))
    
    input_tensor = transform(face_pil).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(pixel_values=input_tensor)
        pred_class = torch.argmax(outputs.logits, dim=-1).item()
        emotion = emotion_labels[pred_class]
    
    cv2.rectangle(image_cv, (x, y), (x+w, y+h), (0, 255, 0), 2)
    
    text_size = cv2.getTextSize(emotion, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
    text_x = x
    text_y = y + h + text_size[1] + 5  
    cv2.putText(image_cv, emotion, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)

output_path = "/AI_projects/emotion regulation/output.png"
plt.figure(figsize=(12,10 ))  
plt.imshow(image_rgb)
plt.axis('off')  
plt.savefig("output_image.png", bbox_inches='tight', pad_inches=0)
print(f"Annotated image saved as {output_path}")