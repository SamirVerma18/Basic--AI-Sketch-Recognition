#importing the libararies
import spaces
from pathlib import Path
import torch
import gradio as gr
from torch import nn
from PIL import Image
import numpy as np


# In interactive environments like Colab, we use Path.cwd() instead of __file__
BASE_DIR = Path.cwd()

##Labels for the basic sketches
LABELS = Path(BASE_DIR / "class_names.txt").read_text().splitlines()

##Initializing the model
model = nn.Sequential(
    nn.Conv2d(1, 32, 3, padding="same"),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding="same"),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(64, 128, 3, padding="same"),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(1152, 256),
    nn.ReLU(),
    nn.Linear(256, len(LABELS)),
)

state_dict = torch.load(BASE_DIR / 'pytorch_model.bin',map_location='cpu',weights_only=True)
model.load_state_dict(state_dict,strict = True)
model.to('cuda')
model.eval()

##making the prediction

@spaces.GPU(duration=10)
def predict(im):

    if isinstance(im, dict):
        im = im.get("composite")

    if im is None:
        return {}

    # Convert image to grayscale
    if isinstance(im, Image.Image):
        image = im.convert("L")
    else:
        image = Image.fromarray(
            np.asarray(im).astype(np.uint8)
        ).convert("L")

    image = image.resize((28, 28))

    arr = np.array(image, dtype=np.float32)

    x = torch.from_numpy(arr)
    x = x.unsqueeze(0).unsqueeze(0)
    x = x / 255.0

    # Move input to the model's device
    x = x.to(next(model.parameters()).device)

    # Debugging information
    print("Input shape:", x.shape, flush=True)
    print("Input device:", x.device, flush=True)
    print("Model device:",
          next(model.parameters()).device,
          flush=True)

    with torch.inference_mode():
        out = model(x)

    probabilities = torch.softmax(out[0], dim=0)

    values, indices = torch.topk(
        probabilities,
        min(5, len(LABELS))
    )

    values = values.cpu().tolist()
    indices = indices.cpu().tolist()

    return {
        LABELS[i]: float(v)
        for i, v in zip(indices, values)
    }



#Now that we have a predict() function. The next step is to define and launch our gradio interface:
interface = gr.Interface(
    fn=predict,
    inputs=gr.Sketchpad(
        type="pil",
        label="Draw your sketch",
        canvas_size=(280, 280)
    ),
    outputs=gr.Label(
        num_top_classes=5,
        label="Model Predictions"
    ),
    title="Basic Ai Sketch Recognition",
    description=(
        "Draw a simple sketch and watch the "
        "AI predict what you have drawn!"
    ),
    article=(
        "<p style='text-align:center'>"
        "Built with PyTorch and Gradio by Samir Verma"
        "</p>"
    ),
    live=False
)

if __name__ == "__main__":
    interface.launch(
        ssr_mode=False,
        show_error=True
    )
