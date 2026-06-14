#!/bin/bash

echo "=================================================="
echo "Sri Lanka Stock Prediction System - Setup"
echo "=================================================="

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo "Installing requirements..."
pip install -r requirements.txt

# Create necessary directories
echo "Creating directories..."
mkdir -p data/raw
mkdir -p data/processed
mkdir -p data/live
mkdir -p models/trained/static
mkdir -p models/trained/adaptive
mkdir -p results
mkdir -p logs

# Check for dataset
echo ""
echo "Checking for dataset..."
python scripts/inspect_csv.py

echo ""
echo "=================================================="
echo "Setup complete!"
echo "=================================================="
echo ""
echo "Next steps:"
echo "1. Ensure dataset is in data/raw/cse_data_2007_2024.csv"
echo "2. Run: python scripts/master_pipeline.py"
echo "3. Run: python app.py"