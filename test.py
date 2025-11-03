"""
Simplified Test Script
Kiểm tra models hoạt động đúng
"""
import os
import sys

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Add models to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

from models.cnn_model import CNNInvoiceDetector
from models.lstm_model import LSTMTextRecognizer
from datetime import datetime, timedelta

print("\n" + "="*70)
print("🧪 TESTING DEEP LEARNING MODELS")
print("="*70)

# Test CNN Model
print("\n📦 Testing CNN Model...")
try:
    cnn = CNNInvoiceDetector(img_height=224, img_width=224)
    cnn.build_model()
    cnn.compile_model()
    
    print("   [OK] CNN Model built successfully")
    print(f"   Architecture: MobileNetV2 + Custom Head")
    print(f"   Input shape: ({cnn.img_height}, {cnn.img_width}, 3)")
    print(f"   Total parameters: {cnn.model.count_params():,}")
except Exception as e:
    print(f"   [ERROR] {e}")

# Test LSTM Model
print("\n[TEST] Testing LSTM Model...")
try:
    lstm = LSTMTextRecognizer(sequence_length=10, num_features=5)
    lstm.build_model()
    lstm.compile_model()
    
    print("   [OK] LSTM Model built successfully")
    print(f"   Architecture: Stacked LSTM with Attention")
    print(f"   Input shape: ({lstm.sequence_length}, {lstm.num_features})")
    print(f"   Total parameters: {lstm.model.count_params():,}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test CNN Prediction
print("\n🔍 Testing CNN Prediction...")
try:
    from PIL import Image
    import numpy as np
    
    # Create dummy invoice image
    dummy_img = Image.new('RGB', (800, 1000), color='white')
    result = cnn.predict_invoice_data(dummy_img)
    
    print("   [OK] CNN Prediction successful")
    print(f"   Invoice ID: {result['invoice_id']}")
    print(f"   Store: {result['store_name']}")
    print(f"   Products detected: {len(result['products'])}")
    print(f"   Confidence: {result['detection_confidence']:.2%}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test LSTM Prediction
print("\n[TEST] Testing LSTM Prediction...")
try:
    # Create dummy invoice history
    dummy_history = []
    for i in range(15):
        dummy_history.append({
            'invoice_id': f'TEST_{i:03d}',
            'store_name': 'Test Store',
            'products': [
                {'product_name': 'Product A', 'quantity': 100 + i*10},
                {'product_name': 'Product B', 'quantity': 50 + i*5}
            ],
            'total_amount': 500000 + i*50000,
            'date': (datetime.now() - timedelta(days=15-i)).isoformat()
        })
    
    prediction = lstm.predict_quantity(dummy_history)
    
    print("   [OK] LSTM Prediction successful")
    print(f"   Predicted quantity: {prediction['predicted_quantity']} products")
    print(f"   Trend: {prediction['trend']}")
    print(f"   Confidence: {prediction['confidence']:.2%}")
except Exception as e:
    print(f"   [ERROR] {e}")

print("\n" + "="*70)
print("[SUCCESS] ALL TESTS COMPLETED")
print("="*70)
print("\n[INFO] Next steps:")
print("   1. Run: python data/generate_dataset.py  (to create dataset)")
print("   2. Run: python train_models.py          (to train models)")
print("   3. Run: python app.py                   (to start web app)")
print("\n")
