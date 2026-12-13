import numpy as np
import onnxruntime as ort
from PIL import Image


def prepare_image(image):
    image = image.resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return np.transpose(array, (2, 0, 1))[None, ...]


session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"],
)

print("Q1 (Output node name):", [o.name for o in session.get_outputs()])
print("Q2 (Target size): 200x200")

img = Image.open("sample.jpeg").convert("RGB")
tensor = prepare_image(img)
print(f"Q3 (R channel [0,0,0,0]): {tensor[0, 0, 0, 0]:.3f}")

output = session.run(["output"], {"input": tensor})[0]
print(f"Q4 (Local ONNX probability): {float(output.squeeze()):.3f}")
