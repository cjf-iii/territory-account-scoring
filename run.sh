#!/usr/bin/env bash
# ============================================================================
# Territory & Account Scoring Model — Launch Script
# ============================================================================
# Generates synthetic data, trains the propensity model, and starts the
# Streamlit application. Handles first-run setup automatically.
#
# Usage:
#   chmod +x run.sh && ./run.sh
# ============================================================================

set -euo pipefail

# Navigate to the project directory (wherever this script lives)
cd "$(dirname "$0")"

echo "=========================================="
echo "  Territory & Account Scoring Model"
echo "=========================================="
echo ""

# Check if streamlit is available; install deps if not
if ! python3 -c "import streamlit" 2>/dev/null; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
    echo ""
fi

# Generate synthetic account data if it doesn't exist
if [ ! -f "data/accounts.csv" ]; then
    echo "Generating synthetic account data..."
    python3 data/generate_accounts.py
    echo ""
fi

# Train the propensity model if it doesn't exist
if [ ! -f "model/propensity_model.joblib" ]; then
    echo "Training propensity-to-buy model..."
    python3 model/train.py
    echo ""
fi

echo "Starting Territory & Account Scoring Model..."
echo "Open your browser to: http://localhost:8502"
echo ""

# Launch the Streamlit app on port 8502 (to avoid conflict with other projects)
streamlit run app.py --server.headless true --server.port 8502
