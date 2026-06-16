"""
app.py — FastAPI Web Application for Sign Language Detection
Uses Faster R-CNN (MobileNet V3 Large FPN) to detect A–J sign language alphabets.
Features:
  - Live camera feed with bounding boxes, labels, and confidence scores
  - Word builder from predicted signs
  - REST endpoints for single image inference
"""

import io
import cv2
import torch
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms.functional as TF
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import base64
import json
import time

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
CLASSES       = ['__background__', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
NUM_CLASSES   = len(CLASSES)          # 11 (including background)
SCORE_THRESH  = 0.5
MODEL_PATH    = "sign_language_fasterrcnn.pth"
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Class colors (BGR for OpenCV)
CLASS_COLORS = {
    'A': (255, 99,  71),  'B': (60,  179, 113), 'C': (30,  144, 255),
    'D': (255, 165,  0),  'E': (186,  85, 211), 'F': (255,  20, 147),
    'G': (0,   206, 209), 'H': (255, 215,   0), 'I': (127, 255,   0),
    'J': (255, 127,  80),
}

# ─────────────────────────────────────────────
# Load Model
# ─────────────────────────────────────────────
def load_model(model_path: str, num_classes: int, device):
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=None,
        weights_backbone=None
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    if Path(model_path).exists():
        state = torch.load(model_path, map_location=device)
        model.load_state_dict(state)
        print(f"✅ Model loaded from {model_path}")
    else:
        print(f"⚠️  Model weights not found at {model_path}. Using random weights.")
        print("    Run the training notebook first to generate weights.")

    model.to(device)
    model.eval()
    return model


model = load_model(MODEL_PATH, NUM_CLASSES, DEVICE)

# ─────────────────────────────────────────────
# Inference Utilities
# ─────────────────────────────────────────────
def preprocess_image(image: Image.Image):
    """Convert PIL image to normalized tensor."""
    img_tensor = TF.to_tensor(image.convert("RGB"))
    return img_tensor


def run_inference(image: Image.Image, score_threshold: float = SCORE_THRESH):
    """Run Faster R-CNN inference on a PIL image."""
    tensor = preprocess_image(image).to(DEVICE)
    with torch.no_grad():
        outputs = model([tensor])

    output = outputs[0]
    boxes   = output['boxes'].cpu().numpy()
    labels  = output['labels'].cpu().numpy()
    scores  = output['scores'].cpu().numpy()

    # Filter by confidence threshold
    mask   = scores >= score_threshold
    boxes  = boxes[mask]
    labels = labels[mask]
    scores = scores[mask]

    return boxes, labels, scores


def draw_predictions(image: Image.Image, boxes, labels, scores):
    """Draw bounding boxes with labels and scores on a PIL image."""
    draw     = ImageDraw.Draw(image)
    try:
        font       = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except Exception:
        font       = ImageFont.load_default()
        font_small = font

    for box, label_idx, score in zip(boxes, labels, scores):
        x1, y1, x2, y2 = box.astype(int)
        class_name = CLASSES[label_idx] if label_idx < len(CLASSES) else "?"
        color      = CLASS_COLORS.get(class_name, (255, 255, 255))
        rgb_color  = (color[0], color[1], color[2])

        # Draw bounding box
        draw.rectangle([x1, y1, x2, y2], outline=rgb_color, width=3)

        # Draw label background
        label_text = f"{class_name}  {score:.2f}"
        bbox_text  = draw.textbbox((x1, y1 - 25), label_text, font=font)
        draw.rectangle(bbox_text, fill=rgb_color)
        draw.text((x1, y1 - 25), label_text, fill="white", font=font)

    return image


def get_best_prediction(labels, scores):
    """Return the class with highest confidence score."""
    if len(scores) == 0:
        return None, 0.0
    best_idx   = np.argmax(scores)
    best_label = CLASSES[labels[best_idx]] if labels[best_idx] < len(CLASSES) else "?"
    best_score = float(scores[best_idx])
    return best_label, best_score


# ─────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────
app = FastAPI(
    title="Sign Language Detection API",
    description="Faster R-CNN based Sign Language Detector for alphabets A–J",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory word buffer
word_buffer: list[str] = []
last_added_time: float = 0.0
WORD_ADD_COOLDOWN = 1.5  # seconds between adding same letter


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def home():
    """Main camera UI page."""
    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Sign Language Detector</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#0f0f1a;color:#eee;font-family:Arial,sans-serif;min-height:100vh}
header{background:#16213e;padding:16px 24px;border-bottom:2px solid #4a90e2}
header h1{color:#4a90e2;font-size:1.4rem}
header p{color:#aaa;font-size:0.8rem;margin-top:4px}
.main{display:flex;gap:16px;padding:16px;flex-wrap:wrap}
.left{flex:2;min-width:300px}
.right{flex:1;min-width:240px;display:flex;flex-direction:column;gap:12px}
.card{background:#1a1a2e;border-radius:10px;padding:16px;border:1px solid #2a2a4a}
.card h3{color:#4a90e2;margin-bottom:10px;font-size:0.95rem}
canvas{width:100%;border-radius:8px;border:2px solid #4a90e2;display:block;background:#000}
video{display:none}
.btns{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
button{padding:8px 16px;border:none;border-radius:6px;cursor:pointer;font-size:0.85rem;font-weight:600}
.b1{background:#4a90e2;color:#fff} .b2{background:#e74c3c;color:#fff}
.b3{background:#f39c12;color:#fff} .b4{background:#27ae60;color:#fff}
button:hover{opacity:0.8}
#predBox{font-size:2.5rem;font-weight:bold;text-align:center;padding:16px;
         background:#0f0f1a;border-radius:8px;color:#4a90e2;min-height:70px;
         display:flex;align-items:center;justify-content:center}
#scoreBox{text-align:center;color:#aaa;font-size:0.8rem;margin-top:4px}
#wordDisplay{font-size:1.5rem;font-weight:bold;color:#27ae60;text-align:center;
             padding:12px;background:#0f0f1a;border-radius:8px;min-height:50px;
             word-break:break-all;display:flex;align-items:center;justify-content:center}
.hist{padding:5px 8px;background:#0f0f1a;border-radius:5px;margin-bottom:4px;
      font-size:0.8rem;display:flex;justify-content:space-between}
.hl{font-weight:bold;color:#4a90e2} .hs{color:#aaa}
#histList{max-height:180px;overflow-y:auto}
.dot{width:9px;height:9px;border-radius:50%;background:#e74c3c;display:inline-block;margin-right:6px}
.dot.on{background:#27ae60;animation:pulse 1s infinite}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.4}}
#status{color:#aaa;font-size:0.78rem;margin-top:6px;text-align:center}
</style>
</head>
<body>
<header>
  <h1>🤟 Sign Language Detector — A to J</h1>
  <p>Faster R-CNN | MobileNet V3 Large FPN</p>
</header>
<div class="main">
  <div class="left">
    <div class="card">
      <h3><span class="dot" id="dot"></span>Live Camera</h3>
      <video id="vid" autoplay playsinline muted></video>
      <canvas id="cv"></canvas>
      <div id="status">Click Start Camera to begin</div>
      <div class="btns">
        <button class="b1" onclick="startCam()">▶ Start Camera</button>
        <button class="b2" onclick="stopCam()">■ Stop</button>
        <button class="b3" onclick="once()">📸 Capture Once</button>
      </div>
    </div>
  </div>
  <div class="right">
    <div class="card">
      <h3>🔍 Prediction</h3>
      <div id="predBox">—</div>
      <div id="scoreBox">Confidence: —</div>
    </div>
    <div class="card">
      <h3>✍️ Word Builder</h3>
      <div id="wordDisplay">_</div>
      <div class="btns">
        <button class="b4" onclick="addL()">➕ Add</button>
        <button class="b3" onclick="addSp()">⎵ Space</button>
        <button class="b2" onclick="clr()">🗑 Clear</button>
        <button class="b1" onclick="del()">⌫ Del</button>
      </div>
    </div>
    <div class="card">
      <h3>📋 History</h3>
      <div id="histList"></div>
    </div>
  </div>
</div>
<script>
var vs=null,iv=null,pred=null,score=0,word="",hist=[];
var vid=document.getElementById('vid');
var cv=document.getElementById('cv');
var ctx2=cv.getContext('2d');

function setStatus(msg){document.getElementById('status').textContent=msg;}

async function startCam(){
  try{
    vs=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480,facingMode:'user'}});
    vid.srcObject=vs;
    vid.onloadedmetadata=function(){
      cv.width=vid.videoWidth||640;
      cv.height=vid.videoHeight||480;
      ctx2.drawImage(vid,0,0);
    };
    await vid.play();
    document.getElementById('dot').classList.add('on');
    setStatus('Camera running — detecting every 1s');
    iv=setInterval(infer,1000);
  }catch(e){
    setStatus('ERROR: '+e.message);
    alert('Camera error: '+e.message+'. Make sure you are on HTTPS or localhost.');
  }
}

function stopCam(){
  if(vs){vs.getTracks().forEach(t=>t.stop());vs=null;}
  if(iv){clearInterval(iv);iv=null;}
  document.getElementById('dot').classList.remove('on');
  setStatus('Camera stopped.');
}

async function once(){await infer();}

async function infer(){
  if(!vid.videoWidth){setStatus('Waiting for camera...');return;}
  cv.width=vid.videoWidth; cv.height=vid.videoHeight;
  ctx2.drawImage(vid,0,0);
  var blob=await new Promise(r=>cv.toBlob(r,'image/jpeg',0.85));
  var fd=new FormData(); fd.append('file',blob,'f.jpg');
  try{
    var r=await fetch('/predict',{method:'POST',body:fd});
    var d=await r.json();
    if(d.annotated_image){
      var img=new Image();
      img.onload=()=>{cv.width=img.width||cv.width;cv.height=img.height||cv.height;ctx2.drawImage(img,0,0);};
      img.src='data:image/jpeg;base64,'+d.annotated_image;
    }
    if(d.best_label){
      pred=d.best_label; score=d.best_score;
      document.getElementById('predBox').textContent=d.best_label;
      document.getElementById('scoreBox').textContent='Confidence: '+(d.best_score*100).toFixed(1)+'%';
      addHist(d.best_label,d.best_score);
      setStatus('Detected: '+d.best_label+' ('+( d.best_score*100).toFixed(1)+'%)');
    }else{
      document.getElementById('predBox').textContent='—';
      document.getElementById('scoreBox').textContent='No detection';
      setStatus('No sign detected');
    }
  }catch(e){setStatus('Inference error: '+e.message);}
}

function addHist(l,s){
  hist.unshift({l:l,s:s,t:new Date().toLocaleTimeString()});
  if(hist.length>10)hist.pop();
  document.getElementById('histList').innerHTML=hist.map(h=>
    '<div class="hist"><span class="hl">'+h.l+'</span><span class="hs">'+(h.s*100).toFixed(1)+'%</span><span style="color:#555;font-size:0.7rem">'+h.t+'</span></div>'
  ).join('');
}

function addL(){if(pred){word+=pred;upd();}}
function addSp(){word+=' ';upd();}
function clr(){word='';upd();}
function del(){word=word.slice(0,-1);upd();}
function upd(){document.getElementById('wordDisplay').textContent=word||'_';}
</script>
</body>
</html>"""
    return HTMLResponse(content=html)


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Run inference on an uploaded image. Returns annotated image + predictions."""
    try:
        contents = await file.read()
        image    = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    boxes, labels, scores = run_inference(image, SCORE_THRESH)

    best_label, best_score = get_best_prediction(labels, scores)

    # Draw on a copy
    annotated = image.copy()
    if len(boxes) > 0:
        annotated = draw_predictions(annotated, boxes, labels, scores)

    # Encode annotated image to base64
    buf = io.BytesIO()
    annotated.save(buf, format="JPEG", quality=85)
    b64_img = base64.b64encode(buf.getvalue()).decode("utf-8")

    # Build response
    detections = []
    for box, lbl, scr in zip(boxes, labels, scores):
        detections.append({
            "class":      CLASSES[lbl] if lbl < len(CLASSES) else "?",
            "score":      float(scr),
            "box":        box.tolist()
        })

    return JSONResponse({
        "detections":      detections,
        "best_label":      best_label,
        "best_score":      best_score,
        "annotated_image": b64_img
    })


@app.post("/predict/json")
async def predict_json(file: UploadFile = File(...)):
    """Returns only JSON predictions without annotated image."""
    try:
        contents = await file.read()
        image    = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    boxes, labels, scores = run_inference(image, SCORE_THRESH)
    best_label, best_score = get_best_prediction(labels, scores)

    detections = [
        {"class": CLASSES[l] if l < len(CLASSES) else "?",
         "score": float(s), "box": b.tolist()}
        for b, l, s in zip(boxes, labels, scores)
    ]
    return {"detections": detections, "best_label": best_label, "best_score": best_score}


@app.get("/health")
async def health():
    return {"status": "ok", "device": str(DEVICE), "classes": CLASSES[1:]}


# ─────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)