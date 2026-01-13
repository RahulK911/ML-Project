from django.shortcuts import render
from django.conf import settings

#ml import
import numpy as np
import tensorflow as tf
from keras.preprocessing import image
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import os


#model Loading
model = tf.keras.models.load_model("Pneumonia_Model.h5")

def predict_pneumonia(img_path, model):

    # Load image
    img = image.load_img(img_path, target_size=(224, 224), color_mode='rgb')
    
    # Convert to array
    img_array = image.img_to_array(img)
    
    # Expand dims for batch
    img_array = np.expand_dims(img_array, axis=0)
    
    # Preprocess for MobileNetV2
    img_array = preprocess_input(img_array)
    
    # Prediction
    prediction = model.predict(img_array)[0][0]
    
    # Output
    if prediction > 0.5:
        print(f"🫁 Pneumonia Detected (Confidence: {prediction*100:.2f}%)")
    else:
        print(f"✅ Normal Chest X-ray (Confidence: {(1-prediction)*100:.2f}%)")
    
    return prediction

def CheckPneumonia(request):
    prediction = None
    if request.method == 'POST' and request.FILES.get('image'):
        image_file = request.FILES['image']
        image_path = os.path.join(settings.MEDIA_ROOT, image_file.name)
        
        # Save the uploaded file to disk
        with open(image_path, 'wb+') as destination:
            for chunk in image_file.chunks():
                destination.write(chunk)

        prediction = predict_pneumonia(image_path,model)
        # if prediction>0.5:
        if prediction > 0.5:
            result="🫁 Pneumonia Detected"
            conf=int(prediction*100)
        else:
            result="✅ Normal Chest X-ray"
            conf=int((1-prediction)*100)

        # print(prediction)
        return render(request,"PneumoniaDetection.html", {'conf': conf,'result':result})
    else:
        return render(request,'PneumoniaDetection.html')