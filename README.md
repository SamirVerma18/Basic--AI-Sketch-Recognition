# Basic--AI-Sketch-Recognition
CNN-based sketch recognition using PyTorch, deployed with Gradio on Hugging Face Spaces.

# 🎨 AI Sketch Recognition

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Deployed-yellow)

## 🚀 Live Demo

[![Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Try%20Live%20Demo-yellow)](https://huggingface.co/spaces/vermasamir789/Basic-sketch-recognition)

Draw a sketch directly in your browser and let the AI predict what you have drawn!

## 📌 Project Overview

AI Sketch Recognition is a computer vision application that uses a Convolutional Neural Network (CNN) to classify hand-drawn sketches.

The application is built using PyTorch and features an interactive Gradio interface deployed on Hugging Face Spaces.

## ✨ Features

- Interactive drawing canvas
- Automatic image preprocessing
- CNN-based sketch classification
- Top 5 predictions with confidence scores
- GPU-supported inference
- Publicly accessible web application

## 🛠️ Technologies Used

- Python
- PyTorch
- NumPy
- Pillow
- Gradio
- Hugging Face Spaces
- Google Colab

## ⚙️ How It Works

1. The user draws a sketch on the Gradio canvas.
2. The image is converted to grayscale.
3. The image is resized to 28 × 28 pixels.
4. Pixel values are normalized and converted into a PyTorch tensor.
5. The CNN processes the input image.
6. Softmax converts the model outputs into probabilities.
7. The top five predictions are displayed.

**Samir Ve

AI & Machine Learning Enthusiast

[GitHub](https://github.com/SamirVerma18)
