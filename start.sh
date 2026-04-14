#!/bin/bash

echo "========================================"
echo "   Ultimate Stable Tracker Launcher"
echo "========================================"
echo

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "ERROR: Virtual environment .venv not found"
    echo "Please create it first: python -m venv .venv"
    exit 1
fi

# Activate virtual environment
echo "Activating virtual environment..."
source .venv/bin/activate

# Check if activation was successful
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to activate virtual environment"
    exit 1
fi

echo "Virtual environment activated successfully!"
echo

# Run the tracker with GPU acceleration
echo "Starting Ultimate Stable Tracker with GPU acceleration..."
echo
echo "Controls:"
echo "  - Press 1-6 to switch between cameras"
echo "  - Press SPACE to pause/resume"
echo "  - Press Q to quit"
echo "  - Press D for debug overlay"
echo "  - Press S for screenshot"
echo

python app_ultimate.py --device cuda:0 --fp16

echo
echo "Tracker stopped. Press Enter to exit..."
read
