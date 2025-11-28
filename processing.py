import os
import cv2
import numpy as np
import torch
import torchvision.transforms as T
from twilio.rest import Client
from unet_model import UNet

# -----------------------------
# Twilio SMS Alert Function
# -----------------------------
ACCOUNT_SID = os.getenv("ACCOUNT_SID")
AUTH_TOKEN = os.getenv("ACCOUNT_SID")
TWILIO_PHONE_NUMBER = os.getenv("ACCOUNT_SID")
YOUR_PHONE_NUMBER = os.getenv("ACCOUNT_SID")

def send_sms_alert(message: str) -> bool:
    """Send SMS using Twilio."""
    if not (ACCOUNT_SID and AUTH_TOKEN and TWILIO_PHONE_NUMBER and YOUR_PHONE_NUMBER):
        print("SMS skipped: Twilio credentials not set.")
        return False
    try:
        client = Client(ACCOUNT_SID, AUTH_TOKEN)
        client.messages.create(body=message, from_=TWILIO_PHONE_NUMBER, to=YOUR_PHONE_NUMBER)
        return True
    except Exception as e:
        print(f"SMS error: {e}")
        return False

# -----------------------------
# Load Crack Detection Model
# -----------------------------
def load_crack_model(model_path='model/crack_model.pth'):
    """Load U-Net model for crack detection."""
    if not os.path.exists(model_path):
        print(f"Model not found at '{model_path}'")
        return None
    try:
        net = UNet(n_channels=3, n_classes=2)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        net.to(device)
        net.load_state_dict(torch.load(model_path, map_location=device))
        net.eval()
        print(f"✅ Model loaded on {device}")
        return net
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

# -----------------------------
# Image Transform
# -----------------------------
_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((512, 512)),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

# -----------------------------
# Detect Cracks
# -----------------------------
def detect_cracks(frame, net, avg_recent_len=0):
    """
    Detect cracks in the frame using U-Net.
    Returns:
        overlay: frame with crack contours/arrows
        mask_resized: binary mask of cracks
        crack_percentage: % area covered by cracks
        crack_count: number of cracks detected
        largest_crack_length: length of largest crack
    """
    h, w = frame.shape[:2]
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_tensor = _transform(img_rgb).unsqueeze(0).to(next(net.parameters()).device)

    with torch.no_grad():
        output = net(img_tensor)
        mask = torch.argmax(output, dim=1).squeeze(0).byte().cpu().numpy()

    mask_resized = cv2.resize(mask, (w,h), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours((mask_resized==1).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    crack_count = len(contours)
    largest_crack_length = 0
    overlay = frame.copy()

    if crack_count > 0:
        largest_contour = max(contours, key=cv2.contourArea)
        largest_crack_length = cv2.arcLength(largest_contour, closed=False)

        # Draw contours with color based on size
        for cnt in contours:
            length = cv2.arcLength(cnt, closed=False)
            if avg_recent_len == 0 or length < avg_recent_len*0.8:
                color=(0,255,0)
            elif length < avg_recent_len*1.2:
                color=(0,255,255)
            else:
                color=(0,0,255)
            cv2.drawContours(overlay,[cnt],-1,color,2)

        # Arrow for largest crack
        M = cv2.moments(largest_contour)
        if M["m00"] != 0:
            cx = int(M["m10"]/M["m00"])
            cy = int(M["m01"]/M["m00"])
            vx,vy,x0,y0 = cv2.fitLine(largest_contour, cv2.DIST_L2,0,0.01,0.01).flatten()
            arrow_len = int(max(10, min(60, largest_crack_length*0.2)))
            end_x = int(cx+vx*arrow_len)
            end_y = int(cy+vy*arrow_len)
            cv2.arrowedLine(overlay,(cx,cy),(end_x,end_y),color,2,tipLength=0.3)

    crack_area = np.sum(mask_resized==1)
    crack_percentage = (crack_area/(w*h))*100 if w*h>0 else 0

    return overlay, mask_resized, crack_percentage, crack_count, largest_crack_length

# -----------------------------
# Synthetic Thermal View
# -----------------------------
def generate_synthetic_thermal_view(frame, mask):
    """Generates a thermal-like view with cracks highlighted in bright blue."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    thermal = cv2.applyColorMap(gray, cv2.COLORMAP_HOT)

    if mask is not None:
        blue_overlay = np.zeros_like(thermal, dtype=np.uint8)
        blue_overlay[:, :, 0] = 255  # B channel
        alpha = 0.7
        crack_mask = (mask == 1)
        thermal[crack_mask] = cv2.addWeighted(thermal, 1 - alpha, blue_overlay, alpha, 0)[crack_mask]

    return thermal