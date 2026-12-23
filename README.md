#  DeepGuard AI – AI-Powered DeepFake Image Detection

DeepGuard AI is a deep learning-based application designed to analyse digital images and identify whether they are potentially **Real or AI-Generated/Manipulated (Fake)**.

Built using Python, PyTorch, Hugging Face Transformers, and Streamlit, the application provides an interactive interface for image analysis, prediction confidence, and detection history.

##  Features

- **AI-Powered Detection:** Uses a pretrained deep learning image classification model.
- **Image Upload:** Supports JPG, JPEG, and PNG formats.
- **Real vs Fake Classification:** Predicts whether an uploaded image is Real or Fake.
- **Confidence Scores:** Displays prediction confidence and individual Real/Fake scores.
- **Visual Analytics:** Interactive charts for understanding prediction results.
- **Detection History:** Tracks analysed images during the current application session.
- **Downloadable Reports:** Allows users to download individual detection reports.
- **Interactive Dashboard:** Simple and user-friendly Streamlit interface.

##  Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Pretrained model integration |
| SigLIP | Image classification architecture |
| Streamlit | Web application interface |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Plotly | Interactive visualisations |
| Pillow | Image loading and processing |

##  Model Information

DeepGuard AI uses the pretrained model:

`prithivMLmods/deepfake-detector-model-v1`

The model is integrated through Hugging Face Transformers and performs binary image classification.

The application processes uploaded images and generates probability scores for the Real and Fake classes.

**Note:** The model's published performance is based on its own evaluation dataset. Actual performance may vary depending on image quality, manipulation techniques, and image sources.

##  Project Structure

```text
DeepGuard-AI/
│
├── app.py
├── detector.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
├── test_images/
└── utils/
```

##  Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sanikasmurthy-san/DeepGuard-AI.git
```

### 2. Navigate to the project directory

```bash
cd DeepGuard-AI
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your default web browser.

##  How It Works

1. The user uploads an image through the Streamlit interface.
2. The image is converted into the required format.
3. The Hugging Face image processor prepares the image.
4. The pretrained SigLIP classification model analyses the image.
5. The application calculates Real and Fake probability scores.
6. The prediction and confidence score are displayed.
7. The result can be downloaded as a text report.

##  Future Improvements

- Improve detection reliability through independent dataset evaluation.
- Add support for additional deepfake generation techniques.
- Integrate explainable AI techniques for visualising suspicious image regions.
- Evaluate performance using precision, recall, F1-score, and confusion matrices.
- Explore additional deepfake detection architectures.

## Disclaimer

DeepGuard AI is an experimental educational project. Its predictions are not definitive proof that an image is authentic or manipulated.

The model may produce incorrect predictions. Results should not be used as the sole basis for legal, professional, or other high-stakes decisions.

##  Author

**Sanika Srinivasamurthy**

B.Tech Computer Science and Engineering

GitHub: [@sanikasmurthy-san](https://github.com/sanikasmurthy-san)

---

 If you find this project interesting, consider giving the repository a star!
