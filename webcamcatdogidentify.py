"""Live dog vs cat prediction from a webcam.

Setup (in the VS Code terminal):
    pip install torch torchvision opencv-python

Run:
    python dog_cat_webcam.py
Press 'q' in the video window to quit.
"""
import cv2
import torch
from torchvision import models

# Pretrained ImageNet model (downloads weights on first run)
weights = models.MobileNet_V3_Small_Weights.DEFAULT
model = models.mobilenet_v3_small(weights=weights).eval()
preprocess = weights.transforms()

# ImageNet class ranges: 151-268 = dog breeds, 281-285 = domestic cats
DOG = slice(151, 269)
CAT = slice(281, 286)
THRESHOLD = 0.25  # below this, show "neither"

cap = cv2.VideoCapture(0)  # change 0 to 1 if you have several cameras
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

with torch.no_grad():
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)  # HWC -> CHW, uint8
        batch = preprocess(tensor).unsqueeze(0)

        probs = torch.softmax(model(batch)[0], dim=0)
        dog, cat = probs[DOG].sum().item(), probs[CAT].sum().item()

        if max(dog, cat) < THRESHOLD:
            label, conf = "neither", max(dog, cat)
        elif dog > cat:
            label, conf = "dog", dog
        else:
            label, conf = "cat", cat

        cv2.putText(frame, f"{label} ({conf:.0%})", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
        cv2.imshow("Dog vs Cat", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
