from flask import Flask, request, jsonify
from datetime import datetime, timedelta, timezone
import os
import json
import sys
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import io
from werkzeug.utils import secure_filename
import logging
from functools import wraps
import traceback

sys.path.insert(0, '/var/www/iotdb-worker')
from koneksi import query_range  # helper IoTDB kamu

# ===================== FLASK APP =====================
app = Flask(__name__)

# ===================== CONFIGURATION =====================
class Config:
    # Model settings
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, "resnet50_best.pth")
    CLASS_NAMES = ["Healthy", "Miner", "Phoma", "Rust"]
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # File upload settings
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
    IMAGE_SIZE = 224

    # Model settings
    NUM_CLASSES = 4
    DROPOUT = 0.5

    # Logging
    LOG_LEVEL = logging.INFO

# Setup logging
logging.basicConfig(
    level=Config.LOG_LEVEL,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================
# RESNET50 MODEL ARCHITECTURE
# ============================================================
class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class ResNet50(nn.Module):
    def __init__(self, num_classes=1000, dropout=0.5):
        super(ResNet50, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512 * Bottleneck.expansion, num_classes)

    def _make_layer(self, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * Bottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * Bottleneck.expansion,
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * Bottleneck.expansion)
            )
        layers = []
        layers.append(Bottleneck(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * Bottleneck.expansion
        for _ in range(1, blocks):
            layers.append(Bottleneck(self.in_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ============================================================
# UTILITY FUNCTIONS
# ============================================================
def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def validate_file_size(file_storage):
    """Validate file size"""
    file_storage.seek(0, os.SEEK_END)
    file_size = file_storage.tell()
    file_storage.seek(0)

    if file_size > Config.MAX_FILE_SIZE:
        return False, f"File too large. Max size: {Config.MAX_FILE_SIZE / 1024 / 1024}MB"

    if file_size == 0:
        return False, "Empty file"

    return True, None


def error_response(error_message, status_code=500):
    """Generate error response"""
    logger.error(f"Error: {error_message}")
    return jsonify({
        "success": False,
        "error": error_message,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }), status_code


# ============================================================
# PREPROCESSING DENGAN OPENCV
# ============================================================
def segment_leaf_adaptive(img_array, target_size=(224, 224)):
    """
    Preprocessing daun kopi dengan OpenCV + return rasio area

    Returns:
        - preprocessed_img: numpy array RGB [224, 224, 3]
        - leaf_ratio: dict dengan persentase green, brown, leaf, background
    """
    try:
        # --- 1. Resize gambar ---
        img_original = cv2.resize(img_array, target_size, interpolation=cv2.INTER_AREA)

        # --- 2. Noise reduction ---
        img_denoised = cv2.bilateralFilter(img_original, d=9, sigmaColor=75, sigmaSpace=75)

        # --- 3. Normalisasi LAB + CLAHE ---
        img_lab = cv2.cvtColor(img_denoised, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(img_lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_normalized = clahe.apply(l)
        img_lab_normalized = cv2.merge([l_normalized, a, b])
        img_normalized = cv2.cvtColor(img_lab_normalized, cv2.COLOR_LAB2BGR)
        img_normalized = cv2.normalize(img_normalized, None, 0, 255, cv2.NORM_MINMAX)

        # Gunakan gambar normalisasi
        img = img_normalized
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # --- 4. Histogram hue dominant ---
        h_channel = img_hsv[:, :, 0]
        hist_h = cv2.calcHist([h_channel], [0], None, [180], [0, 180])
        dominant_hue = np.argmax(hist_h)

        # --- 5. Range warna adaptif ---
        lower_green = np.array([max(dominant_hue - 20, 25), 30, 20])
        upper_green = np.array([min(dominant_hue + 40, 95), 255, 255])
        lower_brown = np.array([5, 50, 20])
        upper_brown = np.array([25, 255, 255])

        mask_green = cv2.inRange(img_hsv, lower_green, upper_green)
        mask_brown = cv2.inRange(img_hsv, lower_brown, upper_brown)

        # --- 6. Combine mask ---
        mask_leaf_raw = cv2.bitwise_or(mask_green, mask_brown)

        # --- 7. Morphology ---
        kernel = np.ones((5, 5), np.uint8)
        mask_after_close = cv2.morphologyEx(mask_leaf_raw, cv2.MORPH_CLOSE, kernel)
        mask_leaf = cv2.morphologyEx(mask_after_close, cv2.MORPH_OPEN, kernel)

        # --- 8. Apply mask ---
        leaf_segmented = cv2.bitwise_and(img_rgb, img_rgb, mask=mask_leaf)

        # --- 9. Ganti background jadi putih ---
        white_bg = np.ones_like(leaf_segmented) * 255
        leaf_with_white_bg = np.where(mask_leaf[..., None] > 0, leaf_segmented, white_bg)

        # --- 10. Hitung persentase area ---
        total_pixels = img.shape[0] * img.shape[1]
        green_pixels = int(np.sum(mask_green > 0))
        brown_pixels = int(np.sum(mask_brown > 0))
        leaf_pixels = int(np.sum(mask_leaf > 0))
        background_pixels = total_pixels - leaf_pixels

        green_percentage = (green_pixels / total_pixels) * 100
        brown_percentage = (brown_pixels / total_pixels) * 100
        leaf_percentage = (leaf_pixels / total_pixels) * 100
        background_percentage = (background_pixels / total_pixels) * 100

        if leaf_pixels > 0:
            green_in_leaf_percentage = (green_pixels / leaf_pixels) * 100
            brown_in_leaf_percentage = (brown_pixels / leaf_pixels) * 100
        else:
            green_in_leaf_percentage = 0
            brown_in_leaf_percentage = 0

        leaf_ratio = {
            "green_percentage": round(green_percentage, 2),
            "brown_percentage": round(brown_percentage, 2),
            "leaf_percentage": round(leaf_percentage, 2),
            "background_percentage": round(background_percentage, 2),
            "green_in_leaf_percentage": round(green_in_leaf_percentage, 2),
            "brown_in_leaf_percentage": round(brown_in_leaf_percentage, 2),
            "total_pixels": int(total_pixels),
            "green_pixels": green_pixels,
            "brown_pixels": brown_pixels,
            "leaf_pixels": leaf_pixels
        }

        return leaf_with_white_bg, leaf_ratio

    except Exception as e:
        logger.error(f"Error in segment_leaf_adaptive: {str(e)}")
        raise


def preprocess_image_pytorch(file_storage, img_size=224):
    """
    Preprocess image untuk PyTorch model dengan OpenCV preprocessing

    Args:
        file_storage: FileStorage object dari Flask request.files

    Returns:
        - tensor: PyTorch tensor ready untuk inference
        - leaf_ratio: dict dengan persentase area
    """
    try:
        # Baca file dari FileStorage
        file_bytes = file_storage.read()
        nparr = np.frombuffer(file_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_bgr is None:
            raise ValueError("Failed to decode image. File may be corrupted or invalid format.")

        # STEP 1: OpenCV preprocessing (segmentasi + ratio)
        preprocessed_np, leaf_ratio = segment_leaf_adaptive(img_bgr, target_size=(img_size, img_size))

        # STEP 2: Convert ke PIL Image
        pil_image = Image.fromarray(preprocessed_np.astype('uint8'), 'RGB')

        # STEP 3: PyTorch transforms
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        image_tensor = transform(pil_image)
        image_tensor = image_tensor.unsqueeze(0)  # Add batch dimension

        # Clear memory
        del file_bytes, nparr, img_bgr, preprocessed_np, pil_image

        return image_tensor, leaf_ratio

    except Exception as e:
        logger.error(f"Error in preprocess_image_pytorch: {str(e)}")
        raise


# ============================================================
# MODEL LOADING (Thread-safe singleton)
# ============================================================
class ModelLoader:
    _instance = None
    _model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance

    def load_model(self):
        """Load model (singleton pattern)"""
        if self._model is None:
            logger.info(f"Loading model from: {Config.MODEL_PATH}")

            if not os.path.exists(Config.MODEL_PATH):
                raise FileNotFoundError(f"Model file not found: {Config.MODEL_PATH}")

            model = ResNet50(num_classes=Config.NUM_CLASSES, dropout=Config.DROPOUT)

            try:
                checkpoint = torch.load(Config.MODEL_PATH, map_location=Config.DEVICE)

                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                    logger.info(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
                    if 'val_acc' in checkpoint:
                        logger.info(f"Model accuracy: {checkpoint['val_acc']:.4f}")
                else:
                    model.load_state_dict(checkpoint)

                model.to(Config.DEVICE)
                model.eval()

                # Disable gradient computation for inference
                for param in model.parameters():
                    param.requires_grad = False

                self._model = model
                logger.info(f"Model loaded successfully on {Config.DEVICE}!")

            except Exception as e:
                logger.error(f"Error loading model: {str(e)}")
                raise

        return self._model

    @property
    def model(self):
        if self._model is None:
            return self.load_model()
        return self._model


# Initialize model loader
model_loader = ModelLoader()

# Load model at startup
logger.info("="*70)
logger.info("☕ COFFEE LEAF DISEASE CLASSIFICATION API")
logger.info("="*70)
logger.info(f"Device: {Config.DEVICE}")
logger.info(f"Classes: {Config.CLASS_NAMES}")

try:
    model = model_loader.load_model()
    logger.info("="*70)
except Exception as e:
    logger.error(f"Failed to load model: {str(e)}")
    logger.error("API will start but predictions will fail!")


# ============================================================
# DECORATORS
# ============================================================
def handle_errors(f):
    """Decorator for error handling"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except Exception as e:
            logger.error(f"Error in {f.__name__}: {str(e)}")
            logger.error(traceback.format_exc())
            return error_response(f"Internal server error: {str(e)}", 500)
    return decorated_function


# ===================== HEALTH CHECK =====================
@app.route("/health", methods=["GET"])
@handle_errors
def health_check():
    """Health check endpoint"""
    model_loaded = model_loader._model is not None

    return jsonify({
        "status": "ok" if model_loaded else "degraded",
        "service": "Coffee Leaf Disease Classification API",
        "device": Config.DEVICE,
        "model_loaded": model_loaded,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }), 200


# ===================== ENDPOINT PREDICT (AI DAUN KOPI) =====================
@app.route("/predict", methods=["POST"])
@handle_errors
def predict():
    """
    Predict coffee leaf disease dari single image

    Expected:
        - file: image file (jpg, jpeg, png)

    Returns JSON with prediction and leaf analysis
    """
    # Validasi file upload
    if "file" not in request.files:
        return error_response("No file uploaded. Please upload an image file.", 400)

    file = request.files["file"]

    if file.filename == "":
        return error_response("Empty filename", 400)

    # Validate file extension
    if not allowed_file(file.filename):
        return error_response(
            f"Invalid file type. Allowed types: {', '.join(Config.ALLOWED_EXTENSIONS)}",
            400
        )

    # Validate file size
    is_valid, error_msg = validate_file_size(file)
    if not is_valid:
        return error_response(error_msg, 400)

    # Reset file pointer after size check
    file.seek(0)

    try:
        # Get model
        model = model_loader.model

        # Preprocess image
        img_tensor, leaf_ratio = preprocess_image_pytorch(file, img_size=Config.IMAGE_SIZE)
        img_tensor = img_tensor.to(Config.DEVICE)

        # Prediction
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        # Extract results
        pred_class = Config.CLASS_NAMES[predicted.item()]
        pred_confidence = confidence.item() * 100
        all_probs = probabilities[0].cpu().numpy() * 100

        # Clear GPU memory if using CUDA
        if Config.DEVICE == 'cuda':
            del img_tensor, outputs, probabilities
            torch.cuda.empty_cache()

        # Build response
        response = {
            "success": True,
            "prediction": {
                "class": pred_class,
                "confidence": round(pred_confidence, 2),
                "all_probabilities": {
                    class_name: round(float(prob), 2)
                    for class_name, prob in zip(Config.CLASS_NAMES, all_probs)
                }
            },
            "leaf_analysis": leaf_ratio,
            "metadata": {
                "device": Config.DEVICE,
                "image_size": Config.IMAGE_SIZE,
                "filename": secure_filename(file.filename)
            },
            "timestamp": datetime.now(timezone.utc).isoformat()
        }

        logger.info(f"Prediction successful: {pred_class} ({pred_confidence:.2f}%)")

        return jsonify(response), 200

    except ValueError as e:
        return error_response(f"Invalid image: {str(e)}", 400)

    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        logger.error(traceback.format_exc())
        return error_response(f"Prediction failed: {str(e)}", 500)


# ===================== INFO ENDPOINT =====================
@app.route("/info", methods=["GET"])
@handle_errors
def info():
    """Get API information"""
    return jsonify({
        "service": "Coffee Leaf Disease Classification API",
        "version": "1.1.0",
        "model": "ResNet50",
        "classes": Config.CLASS_NAMES,
        "device": Config.DEVICE,
        "limits": {
            "max_file_size_mb": Config.MAX_FILE_SIZE / 1024 / 1024,
            "allowed_extensions": list(Config.ALLOWED_EXTENSIONS),
            "image_size": Config.IMAGE_SIZE
        },
        "endpoints": {
            "health": "/health (GET)",
            "predict": "/predict (POST)",
            "info": "/info (GET)",
            "sensors_daily": "/sensors/daily (GET)",
            "sensors_weekly": "/sensors/weekly (GET)"
        },
        "usage": {
            "endpoint": "/predict",
            "method": "POST",
            "content_type": "multipart/form-data",
            "parameters": {
                "file": f"Image file ({', '.join(Config.ALLOWED_EXTENSIONS)})"
            },
            "example_curl": "curl -X POST -F 'file=@leaf.jpg' http://localhost:8000/predict"
        }
    }), 200


# ===================== ENDPOINT SENSOR (IoTDB) =====================
@app.route("/sensors/daily", methods=["GET"])
@handle_errors
def sensors_daily():
    """
    Ambil data X jam terakhir (default 24 jam)
    """
    try:
        hours = int(request.args.get("hours", "24"))

        # Validate hours range
        # if hours < 1 or hours > 168:  # Max 1 week
        #    return error_response("Hours must be between 1 and 168", 400)

        now = datetime.now(timezone.utc)
        start = now - timedelta(hours=hours)
        points = query_range(start, now)

        return jsonify({
            "success": True,
            "range": {
                "start": start.isoformat(),
                "end": now.isoformat(),
                "hours": hours
            },
            "points": points,
            "count": len(points) if isinstance(points, list) else 0
        }), 200

    except ValueError:
        return error_response("Invalid hours parameter. Must be an integer.", 400)


@app.route("/sensors/weekly", methods=["GET"])
@handle_errors
def sensors_weekly():
    """
    Ambil data X hari terakhir (default 7 hari)
    """
    try:
        days = int(request.args.get("days", "7"))

        # Validate days range
        # if days < 1 or days > 365:  # Max 1 year
        #    return error_response("Days must be between 1 and 365", 400)

        now = datetime.now(timezone.utc)
        start = now - timedelta(days=days)
        points = query_range(start, now)

        return jsonify({
            "success": True,
            "range": {
                "start": start.isoformat(),
                "end": now.isoformat(),
                "days": days
            },
            "points": points,
            "count": len(points) if isinstance(points, list) else 0
        }), 200

    except ValueError:
        return error_response("Invalid days parameter. Must be an integer.", 400)


# ===================== ERROR HANDLERS =====================
@app.errorhandler(404)
def not_found(error):
    return error_response("Endpoint not found", 404)


@app.errorhandler(405)
def method_not_allowed(error):
    return error_response("Method not allowed", 405)


@app.errorhandler(413)
def request_entity_too_large(error):
    return error_response(
        f"File too large. Maximum size: {Config.MAX_FILE_SIZE / 1024 / 1024}MB",
        413
    )


@app.errorhandler(500)
def internal_server_error(error):
    logger.error(f"Internal server error: {str(error)}")
    return error_response("Internal server error", 500)


# ===================== MAIN =====================
if __name__ == "__main__":
    logger.info("\n" + "="*70)
    logger.info("🚀 Starting Coffee Leaf Disease Classification API")
    logger.info("="*70)
    logger.info(f"📡 Server running on: http://0.0.0.0:8000")
    logger.info(f"📋 Health check: http://0.0.0.0:8000/health")
    logger.info(f"🔍 Predict endpoint: http://0.0.0.0:8000/predict")
    logger.info(f"ℹ️  API info: http://0.0.0.0:8000/info")
    logger.info("="*70 + "\n")

    # Note: Untuk production, gunakan Gunicorn instead of Flask dev server
    app.run(host="0.0.0.0", port=8000, debug=False, threaded=True)