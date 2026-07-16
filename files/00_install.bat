@echo off
echo ============================================
echo  INSTALL SEMUA LIBRARY MODUL 2 ML
echo ============================================

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install timm
pip install fastapi uvicorn python-multipart pillow
pip install insightface onnxruntime opencv-python
pip install numpy matplotlib scikit-learn
pip install requests

echo.
echo ============================================
echo  SELESAI! Semua library sudah terinstall.
echo ============================================
pause
