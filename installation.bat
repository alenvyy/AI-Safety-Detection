@echo off
echo Creating virtual environment

python -m venv venv

venv\Scripts\activate

echo Installing dependencies

pip install cmake setuptools scipy ultralytics opencv-python mediapipe imutils torch

