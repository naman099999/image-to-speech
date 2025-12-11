import cv2
import pytesseract
import pyttsx3
from PIL import Image
import numpy as np
import platform
import os

# ------------------------------------------
# 1. Optional: Set Tesseract Path for Windows
# ------------------------------------------
system_os = platform.system()

if system_os == "Windows":
    # IMPORTANT: Change this only for your Windows PC
    # Users on GitHub should install Tesseract separately
    possible_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(possible_path):
        pytesseract.pytesseract.tesseract_cmd = possible_path
    else:
        print("⚠ Tesseract path not found. Please update the path in main.py.")
else:
    # On Linux/Mac, Tesseract auto-detects if installed
    pass


# ------------------------------------------
# 2. Preprocessing Function (Improves OCR)
# ------------------------------------------
def preprocess_image(image_path):
    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError("Image not found. Check the path.")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.2, fy=1.2, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    return thresh


# ------------------------------------------
# 3. OCR Function (Supports Hindi + English)
# ------------------------------------------
def extract_text(image_path):
    processed = preprocess_image(image_path)

    # OCR for Hindi + English
    text = pytesseract.image_to_string(
        processed,
        lang="hin+eng",
        config="--oem 3 --psm 6"
    )
    return text.strip()


# ------------------------------------------
# 4. Text-to-Speech
# ------------------------------------------
def speak_text(text):
    engine = pyttsx3.init()
    engine.setProperty("rate", 165)
    engine.setProperty("volume", 0.9)
    engine.say(text)
    engine.runAndWait()


# ------------------------------------------
# 5. Main Execution
# ------------------------------------------
if __name__ == "__main__":
    # Default sample image (works for GitHub users)
    image_path = "samples/sample.jpg"

    if not os.path.exists(image_path):
        print("⚠ sample.jpg not found! Place your image in /samples folder.")
        exit()

    print("\n🔍 Extracting text from image...\n")
    text = extract_text(image_path)
    print("📝 Extracted Text:\n")
    print(text)
    print("\n🔊 Speaking text...\n")

    if text.strip() != "":
        speak_text(text)
    else:
        print("⚠ No readable text found in the image.")
