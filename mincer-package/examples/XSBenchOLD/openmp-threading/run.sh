#!/bin/bash

# Run XSBench with OpenMP threading
# This script runs XSBench and captures its output for reproducibility testing

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Set default number of threads if not set
if [ -z "$OMP_NUM_THREADS" ]; then
    export OMP_NUM_THREADS=4
fi

echo "Running XSBench with OpenMP threading..."
echo "Working directory: $(pwd)"
echo "Date: $(date)"
echo "OpenMP Threads: $OMP_NUM_THREADS"
echo "==========================================="

# Check if XSBench executable exists
if [ ! -x "./XSBench" ]; then
    echo "ERROR: XSBench executable not found in $(pwd)"
    exit 1
fi

# Run XSBench with safe parameters that work reliably
# Using small size with increased particles for more realistic test
./XSBench -s small -p 10000 -t $OMP_NUM_THREADS

echo "==========================================="
echo "XSBench run completed at: $(date)"