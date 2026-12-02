# Skin Cancer Detection Web

A Django website that classifies skin-lesion images as benign or malignant with a
convolutional neural network (TensorFlow/Keras), shows a Grad-CAM heatmap of the
regions the model looked at, and includes health information pages and a chatbot.

## Run it (Windows 10/11, nothing installed beforehand)

1. **Code → Download ZIP**, then right-click the ZIP → **Extract All…**
2. Double-click **`Start Skin Cancer Detection.bat`**

The first start needs the internet and takes about 10–30 minutes. It:

- downloads a private copy of Python 3.11 into `%LOCALAPPDATA%\SkinCancerDetection`
- installs the libraries from `requirements.txt` there
- downloads the trained model (`skin_lesion_classifier.h5`, 533 MB) from the
  [model-v1 release](https://github.com/ibiii786/Skin-Cancer-Detection/releases/tag/model-v1)
- creates the database with the site content, starts the server, and opens Chrome already signed in

Later starts take about a minute. See [HOW TO RUN.txt](HOW%20TO%20RUN.txt) for
step-by-step instructions. Test images are in `Sample Images/`.

## Manual setup (developers)

```powershell
py -3.11 -m venv venv311
venv311\Scripts\activate
pip install -r requirements.txt
# download skin_lesion_classifier.h5 from the model-v1 release into this folder
python manage.py migrate
python manage.py loaddata site_content
python manage.py runserver
```

## Contents

| Path | What it is |
| --- | --- |
| `cancer_classifier/` | Prediction, Grad-CAM, dashboard, health pages, chatbot |
| `accounts/` | Sign-up / sign-in (plus the launcher's local-only demo sign-in) |
| `launcher/` | The one-click starter used by the `.bat` file |
| `Skin Lession/` | A small set of training images |
| `Sample Images/` | Held-out benign / malignant images for demos |
| `skin-cancer-classify.ipynb` | Notebook used to train the CNN |
| `train_traditional_models.py`, `train_mobilenet.py` | Extra training scripts |
| `retrain_mobilenetv2/` | A MobileNetV2 retrain experiment (not used by the site) |
