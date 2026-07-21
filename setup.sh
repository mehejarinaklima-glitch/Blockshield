#!/bin/bash
# BlockShield Setup — Mac M2
# Usage: chmod +x setup.sh && ./setup.sh

set -e   # stop on any error

echo "======================================================"
echo " BlockShield — Mac M2 Setup"
echo "======================================================"

# Check Python 3.10+
PY=$(python3 -c "import sys; print(sys.version_info >= (3,10))")
if [ "$PY" != "True" ]; then
  echo "❌ Python 3.10+ required. Install from https://python.org"
  exit 1
fi
echo "✅ Python OK: $(python3 --version)"

# Virtual environment
if [ ! -d "blockshield_env" ]; then
  python3 -m venv blockshield_env
  echo "✅ Virtual environment created"
else
  echo "✅ Virtual environment already exists"
fi

source blockshield_env/bin/activate
pip install --upgrade pip --quiet

echo ""
echo "Installing packages (3-5 minutes)..."
pip install -r requirements.txt --quiet
echo "✅ All packages installed"

# Create folder structure
mkdir -p data/cic_ids_2017 data/ctu13 data/unsw_nb15 data/iot23
mkdir -p outputs/models outputs/plots outputs/ledger
echo "✅ Folders created"

echo ""
echo "======================================================"
echo " Setup complete!"
echo ""
echo " NEXT STEP: Activate env then test:"
echo "   source blockshield_env/bin/activate"
echo "   python run_demo.py"
echo ""
echo " DATASETS TO DOWNLOAD (see README.md for links):"
echo "   data/cic_ids_2017/   ← CIC-IDS-2017 CSV files"
echo "   data/ctu13/          ← CTU-13 .binetflow files"
echo "   data/unsw_nb15/      ← UNSW-NB15 CSV files"
echo "   data/iot23/          ← IoT-23 labeled CSV (optional)"
echo "======================================================"
