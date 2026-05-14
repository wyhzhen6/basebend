import matplotlib.pyplot as plt
import sys
import os
import numpy as np
from scipy.optimize import linear_sum_assignment

def load_rttm(filepath):
    segments = []
    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found")
        return []
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8: continue
            try:
                start = float(parts[3])
                duration = float(parts[4])
                speaker = parts[7]
                segments.append((start, start + duration, speaker))
            except ValueError:
                continue
    return segments

def get_overlap(seg1, seg2):
    # seg = (start, end)
    return max(0, min(seg1[1], seg2[1]) - max(seg1[0], seg2[0]))

def align_speakers(ref_segments, hyp_segments):
    ref_spks = sorted(list(set(s[2] for s in ref_segments)))
    hyp_spks = sorted(list(set(s[2] for s in hyp_segments)))
    
    if not ref_spks or not hyp_spks:
        return {s: s for s in hyp_spks}
    
    # Cost matrix: negative overlap (we want to maximize overlap)
    cost_matrix = np.zeros((len(ref_spks), len(hyp_spks)))
    
    for i, r_spk in enumerate(ref_spks):
        r_segs = [s for s in ref_segments if s[2] == r_spk]
        for j, h_spk in enumerate(hyp_spks):
            h_segs = [s for s in hyp_segments if s[2] == h_spk]
            overlap = 0
            for r_s in r_segs:
                for h_s in h_segs:
                    overlap += get_overlap(r_s, h_s)
            cost_matrix[i, j] = -overlap
            
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    mapping = {}
    for r_idx, h_idx in zip(row_ind, col_ind):
        mapping[hyp_spks[h_idx]] = ref_spks[r_idx]
        
    # For any hyp_spks not mapped, just keep them or map to a "new" ID
    for h_spk in hyp_spks:
        if h_spk not in mapping:
            mapping[h_spk] = f"unmapped_{h_spk}"
            
    return mapping

def plot_rttms(rttm_files, labels, output_path, start_time=None, end_time=None):
    plt.rcParams.update({'font.size': 12})
    fig, ax = plt.subplots(figsize=(16, 8))
    
    all_data = []
    for f in rttm_files:
        all_data.append(load_rttm(f))
    
    ref_data = all_data[0] # Assume first file is GT
    ref_spks = sorted(list(set(s[2] for s in ref_data)))
    
    # Assign colors to GT speakers
    cmap = plt.get_cmap('tab10')
    spk_to_color = {spk: cmap(i % 10) for i, spk in enumerate(ref_spks)}
    
    # Map other files to GT
    mappings = [None] * len(all_data)
    mappings[0] = {s: s for s in ref_spks}
    for i in range(1, len(all_data)):
        mappings[i] = align_speakers(ref_data, all_data[i])
        print(f"Mapping for {labels[i]}: {mappings[i]}")

    for i, (segs, label, mapping) in enumerate(zip(all_data, labels, mappings)):
        y_base = len(labels) - 1 - i
        
        for start, end, spk in segs:
            if start_time is not None and end < start_time:
                continue
            if end_time is not None and start > end_time:
                continue
            
            plot_start = max(start, start_time) if start_time is not None else start
            plot_end = min(end, end_time) if end_time is not None else end
            
            if plot_start < plot_end:
                mapped_spk = mapping.get(spk, spk)
                # If the mapped speaker is in our GT colors, use it. 
                # Otherwise assign a new color if it's a "new" speaker found by diarization
                if mapped_spk not in spk_to_color:
                    spk_to_color[mapped_spk] = cmap(len(spk_to_color) % 10)
                
                color = spk_to_color[mapped_spk]
                ax.barh(y_base, plot_end - plot_start, left=plot_start, height=0.6, 
                        color=color, edgecolor='black', linewidth=0.5, label=mapped_spk)

    # Legend (only unique labels)
    handles, legend_labels = ax.get_legend_handles_labels()
    by_label = {}
    for h, l in zip(handles, legend_labels):
        if l not in by_label:
            by_label[l] = h
    
    if by_label:
        # Sort legend by speaker name
        sorted_keys = sorted(by_label.keys())
        ax.legend([by_label[k] for k in sorted_keys], sorted_keys, 
                  loc='upper left', bbox_to_anchor=(1, 1), title="Speakers")

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels[::-1])
    ax.set_xlabel('Time (seconds)')
    ax.set_title(f'Speaker Diarization Comparison ({start_time}s - {end_time}s)', fontsize=16)
    
    if start_time is not None and end_time is not None:
        ax.set_xlim(start_time, end_time)
    
    ax.xaxis.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Successfully saved comparison plot to: {output_path}")

def find_busy_segment(segments, window_size=60):
    if not segments: return 0, window_size
    max_turns = 0
    best_start = 0
    duration = segments[-1][1]
    for s in range(0, int(duration), 10):
        end = s + window_size
        turns = sum(1 for seg_s, seg_e, spk in segments if seg_s >= s and seg_s < end)
        if turns > max_turns:
            max_turns = turns
            best_start = s
    return best_start, best_start + window_size

if __name__ == "__main__":
    if len(sys.argv) < 5:
        print("Usage: python3 visualize_rttms.py <gt_rttm> <noisy_rttm> <se_rttm> <output_png> [start_time] [end_time]")
        sys.exit(1)
        
    gt_rttm = sys.argv[1]
    noisy_rttm = sys.argv[2]
    se_rttm = sys.argv[3]
    output_png = sys.argv[4]
    
    gt_segs = load_rttm(gt_rttm)
    
    if len(sys.argv) > 6:
        start = float(sys.argv[5])
        end = float(sys.argv[6])
    else:
        print("Automatically searching for the most active 60s segment in GT...")
        start, end = find_busy_segment(gt_segs)
        print(f"Selected segment: {start}s - {end}s")
    
    plot_rttms([gt_rttm, noisy_rttm, se_rttm], 
               ["GT", "Original (Noisy)", "Enhanced (SE)"], 
               output_png, start, end)
