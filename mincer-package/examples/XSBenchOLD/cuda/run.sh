#!/bin/bash
set -e

echo "=== XSBench CUDA Energy and Performance Test ==="
echo "Running XSBench CUDA with NVML energy + performance monitoring in Docker..."
echo "Date: $(date)"
echo ""

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Working directory: $(pwd)"
echo "Host GPU Information:"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,power.draw,temperature.gpu --format=csv,noheader,nounits
else
    echo "nvidia-smi not available on host"
fi
echo ""

echo "=== Starting XSBench CUDA Simulation in Docker Container ==="
echo "Using final_dock container with PAPI NVML support..."
echo "==========================================="

# Check if final_dock image exists
if ! sudo docker images | grep -q "final_dock"; then
    echo "ERROR: final_dock Docker image not found!"
    echo "Available images:"
    sudo docker images
    exit 1
fi

# Create a simple script inside the container to run XSBench
# We'll mount the current directory and run XSBench with NVML monitoring
sudo docker run --rm --gpus all \
    -v "${SCRIPT_DIR}:/workspace" \
    -w /workspace \
    final_dock bash -c "
        echo 'Container GPU Information:'
        nvidia-smi --query-gpu=name,power.draw,temperature.gpu --format=csv,noheader,nounits 2>/dev/null || echo 'nvidia-smi not available in container'
        echo ''
        echo 'Starting XSBench simulation...'
        ./XSBench -m event
    "

echo "==========================================="
echo "XSBench CUDA run completed at: $(date)"
echo ""

# Show final GPU state
echo "=== Final Host GPU State ==="
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,power.draw,temperature.gpu --format=csv,noheader,nounits
fi
echo "=== XSBench CUDA Test Complete ==="
