import os, sys
import numpy as np

# Ensure Django settings are available if needed
os.environ.setdefault('DJANGO_SETTINGS_MODULE',
                      'skin_cancer_detector.settings')

# Add project root to sys.path
project_root = r'C:\Users\ghula\Desktop\Skin Cancer Cell Detection\Skin-Cancer-Dection-Web-main'
sys.path.append(project_root)

import django
django.setup()

import tensorflow as tf
from django.conf import settings

model_path = os.path.join(settings.BASE_DIR, 'skin_lesion_classifier.h5')
print('Attempting to load model from', model_path)
model = tf.keras.models.load_model(model_path)
print('Model loaded, layers:', len(model.layers))

# Determine input shape (skip batch dimension)
input_shape = model.input_shape[1:]
print('Model input shape (excluding batch):', input_shape)

# Create dummy array of zeros matching the input shape
dummy = np.zeros((1,) + tuple(input_shape))

prediction = model.predict(dummy)
print('Dummy prediction shape:', prediction.shape)
print('Prediction sample (first element):', prediction[0])
