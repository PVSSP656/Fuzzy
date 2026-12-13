# Fuzzy MRI Segmentation Demo

An experimental Streamlit application that explores fuzzy c-means (FCM) clustering for highlighting candidate regions in grayscale brain MRI images.

The project combines image preprocessing, a simple brain-region mask, fuzzy clustering, cluster selection heuristics, and morphological post-processing in an interactive interface.

> [!WARNING]
> **Research and educational prototype only.** This application is not a medical device, has not been clinically validated, and must not be used to diagnose, screen, or make treatment decisions. A highlighted region is an algorithmic output—not a confirmed tumour. MRI interpretation must be performed by qualified medical professionals.

## What it demonstrates

- Upload and convert an image to grayscale.
- Normalize image intensities for numerical processing.
- Estimate a foreground/brain-region mask using Otsu thresholding and morphological operations.
- Apply fuzzy c-means clustering to the selected pixels.
- Select a candidate cluster using intensity and cluster-size heuristics.
- Visualize intermediate and post-processed segmentation outputs.

The cluster-selection rules are heuristic. They do not establish that a selected region is tumour tissue, and results can vary with image modality, acquisition settings, preprocessing, and anatomy.

## Technology

- Python
- Streamlit
- NumPy
- SciPy (morphological operations)
- scikit-fuzzy (fuzzy c-means)
- Matplotlib
- Pillow

## Run locally

Use Python 3.10 or later, create a virtual environment, and install the dependencies:

```bash
git clone https://github.com/PVSSP656/Fuzzy.git
cd Fuzzy
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\\Scripts\\Activate.ps1
```

Install and launch:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open it in a browser and upload a suitable grayscale MRI image.

## Limitations

- The current approach is intensity-based and does not use a trained neural network.
- The brain mask and candidate-cluster selection are heuristic.
- No clinical ground-truth validation or external benchmark is established by this repository.
- Image quality, MRI sequence, scanner settings, and preprocessing can substantially affect the output.
- The app should be treated as a visualization and learning exercise, not a reliable segmentation system.

## Possible next steps

- Add a documented, reproducible evaluation protocol using an appropriate public dataset and expert-annotated masks.
- Report segmentation metrics such as Dice and IoU only against verified ground truth.
- Compare heuristic FCM with established segmentation baselines.
- Add tests for preprocessing, masking, and clustering edge cases.

## Author

**P. V. S. Subramanya Prasad**
