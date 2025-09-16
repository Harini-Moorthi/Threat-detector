import os
import torch
import time
import torchvision.transforms as transforms
from PIL import Image
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
import torch.nn as nn
import torchvision.models as models
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from webdriver_manager.chrome import ChromeDriverManager
import requests
from io import BytesIO

# Constants for configuration
USERNAME = "XXXX"
PASSWORD = "YYYY"
CHROMEDRIVER_PATH = ChromeDriverManager().install()

# ---- Model Loading ----
BASE_DIR = os.path.dirname(__file__)
model_path = os.path.join(BASE_DIR, "model", "knife_classifier (2).pth")

model = models.mobilenet_v2(pretrained=False)
model.classifier[1] = nn.Linear(model.last_channel, 3)

state_dict = torch.load(model_path, map_location=torch.device('cpu'))
model.load_state_dict(state_dict)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ---- Prediction Helper ----
def predict_image(img):
    img_tensor = transform(img).unsqueeze(0)
    
    
    model.eval()
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.softmax(outputs, dim=1)  # Probabilities for 3 classes

        class_idx = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][class_idx].item()

        label_map = {0: "Knife Detected", 1: "Revolver Detected", 2: "No Threat Detected"}

        threshold = 0.5
        if confidence > threshold:
            return f"{label_map[class_idx]} (Confidence: {confidence:.2f})"
        else:
            return "Uncertain Prediction"

# ---- Instagram Post Downloader ----
def download_instagram_posts(insta_handle, download_dir):
    options = Options()
    options.add_argument("--headless")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1920,1080")

    service = Service(CHROMEDRIVER_PATH)

    driver = webdriver.Chrome(service=service, options=options)
    login_url = 'https://www.instagram.com/accounts/login/'

    try:
        driver.get(login_url)
        time.sleep(5)

        username_input = driver.find_element(By.NAME, 'username')
        password_input = driver.find_element(By.NAME, 'password')

        username_input.send_keys(USERNAME)
        password_input.send_keys(PASSWORD)

        login_button = driver.find_element(By.XPATH, "//button[@type='submit']")
        login_button.click()

        time.sleep(5)

        url = f'https://www.instagram.com/{insta_handle}/'
        driver.get(url)
        time.sleep(5)

        for _ in range(3):
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(3)

        image_elements = driver.find_elements(By.XPATH, '//img')

        os.makedirs(download_dir, exist_ok=True)

        for i, img_elem in enumerate(image_elements[:5], start=1):
            img_url = img_elem.get_attribute('src')
            response = requests.get(img_url)

            if response.status_code == 200:
                img = Image.open(BytesIO(response.content))
                img.save(os.path.join(download_dir, f'image_{i}.jpg'))

    finally:
        driver.quit()

# ---- Main View ----
def detect_image(request):
    results = []
    fs = FileSystemStorage()

    if request.method == 'POST':
        if request.FILES.get('single_image'):
            image_file = request.FILES['single_image']
            filename = fs.save(image_file.name, image_file)
            uploaded_url = fs.url(filename)

            img = Image.open(image_file).convert('RGB')
            remark = predict_image(img)
            results.append({"sno": 1, "image_url": uploaded_url, "remark": remark})

        elif request.FILES.getlist('multi_images'):
            for i, image_file in enumerate(request.FILES.getlist('multi_images'), start=1):
                filename = fs.save(image_file.name, image_file)
                uploaded_url = fs.url(filename)

                img = Image.open(image_file).convert('RGB')
                remark = predict_image(img)
                results.append({"sno": i, "image_url": uploaded_url, "remark": remark})

        elif request.FILES.get('video_file'):
            results.append({"sno": 1, "image_url": "", "remark": "Video processing not implemented yet"})

        elif request.POST.get('insta_handle'):
            handle = request.POST.get('insta_handle', '').strip()

            if handle:
                print(f"[DEBUG] Received Instagram handle: {handle}")

                download_dir = os.path.join(BASE_DIR, 'insta_downloads', handle)

                try:
                    download_instagram_posts(handle, download_dir)

                    for i, file in enumerate(os.listdir(download_dir), start=1):
                        if file.endswith('.jpg'):
                            img_full = os.path.join(download_dir, file)
                            img = Image.open(img_full).convert('RGB')
                            remark = predict_image(img)

                            with open(img_full, 'rb') as f:
                                new_filename = fs.save(file, f)
                            uploaded_url = fs.url(new_filename)

                            results.append({"sno": i, "image_url": uploaded_url, "remark": remark})

                except Exception as e:
                    return render(request, 'home.html', {"results": [], "error": f"Selenium Error: {str(e)}"})

    return render(request, 'home.html', {"results": results})
