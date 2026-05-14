#!/bin/bash

# Define paths
GT_RTTM="/home3/yihao/Research/basebend/label_real_data/5min.rttm"
NOISY_RTTM="/home3/yihao/Research/Code/DiariZen/results/label_real_data/noisy/5min.rttm"
SE_RTTM="/home3/yihao/Research/Code/DiariZen/results/label_real_data/se/5min.rttm"

OUTPUT_DIR="plots_comparison"
mkdir -p $OUTPUT_DIR

echo "Generating comparison plots for significant segments..."

# Segment 1: 0 - 60s (Beginning)
python3 visualize_rttms.py "$GT_RTTM" "$NOISY_RTTM" "$SE_RTTM" "$OUTPUT_DIR/segment_0_60.png" 0 60

# Segment 2: 150 - 210s (Busy section found earlier)
python3 visualize_rttms.py "$GT_RTTM" "$NOISY_RTTM" "$SE_RTTM" "$OUTPUT_DIR/segment_150_210.png" 150 210

# Segment 3: 240 - 300s (End section)
python3 visualize_rttms.py "$GT_RTTM" "$NOISY_RTTM" "$SE_RTTM" "$OUTPUT_DIR/segment_240_300.png" 240 300

echo "Done! Plots are saved in $OUTPUT_DIR/"
