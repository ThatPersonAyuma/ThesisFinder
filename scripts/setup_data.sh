#!/bin/bash
# Setup data for Railway deployment

DATA_DIR="/app/data"
DATASET_FILE="$DATA_DIR/completed.parquet"

echo "Checking dataset..."

if [ -f "$DATASET_FILE" ]; then
    SIZE=$(stat -f%z "$DATASET_FILE" 2>/dev/null || stat -c%s "$DATASET_FILE" 2>/dev/null)
    echo "✓ Dataset found: $DATASET_FILE ($SIZE bytes)"
else
    echo "✗ Dataset not found: $DATASET_FILE"
    echo "Please upload dataset to Railway Volume at /data/completed.parquet"
    echo "Or provide DATASET_URL environment variable for auto-download"
    
    # Optional: download from URL if provided
    if [ ! -z "$DATASET_URL" ]; then
        echo "Downloading dataset from $DATASET_URL..."
        mkdir -p "$DATA_DIR"
        curl -L "$DATASET_URL" -o "$DATASET_FILE"
        echo "✓ Dataset downloaded"
    fi
fi

echo "Data setup complete"
