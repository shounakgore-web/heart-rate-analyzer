"""
Heart Rate Waveform Analysis Tool
Analyzes Minor Axis data from CSV files to detect heart rate cycles
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class HeartRateAnalyzer:
    def __init__(self, main_path):
        """
        Initialize the Heart Rate Analyzer
        
        Args:
            main_path (str): Main directory path containing subfolders with CSV files
        """
        self.main_path = Path(main_path)
        if not self.main_path.exists():
            raise ValueError(f"Path does not exist: {main_path}")
    
    def find_csv_files(self):
        """Find all CSV files in subfolders"""
        csv_files = list(self.main_path.rglob("*.csv"))
        # Exclude any files that already have 'hrcycles' in the name
        csv_files = [f for f in csv_files if 'hrcycles' not in f.name.lower()]
        return csv_files
    
    def smooth_signal(self, signal, window_length=11, polyorder=3):
        """Apply Savitzky-Golay filter to smooth the signal"""
        if len(signal) < window_length:
            window_length = len(signal) if len(signal) % 2 == 1 else len(signal) - 1
            if window_length < polyorder + 2:
                return signal
        return savgol_filter(signal, window_length, polyorder)
    
    def compute_derivatives(self, signal):
        """Compute first and second derivatives"""
        first_deriv = np.gradient(signal)
        second_deriv = np.gradient(first_deriv)
        return first_deriv, second_deriv
    
    def detect_cycles(self, signal, first_deriv, second_deriv):
        """
        Detect heart rate cycles using derivatives and peak detection
        
        Returns:
            list of dicts containing cycle information
        """
        cycles = []
        
        # Smooth the signal for better peak detection
        smoothed_signal = self.smooth_signal(signal)
        
        # Find systolic peaks (maximum points in the signal)
        # Using prominence to find significant peaks
        prominence = np.std(smoothed_signal) * 0.5
        peaks, _ = find_peaks(smoothed_signal, prominence=prominence, distance=20)
        
        if len(peaks) == 0:
            print("  Warning: No peaks detected in signal")
            return cycles
        
        # For each peak, find the surrounding cycle boundaries
        for i, peak_idx in enumerate(peaks):
            # Find valleys (minima) before and after the peak
            # Search window around the peak
            search_before = max(0, peak_idx - 50)
            search_after = min(len(smoothed_signal), peak_idx + 50)
            
            # Find the minimum before the peak (start of cycle)
            if i == 0:
                # For first peak, use beginning or find minimum before peak
                before_segment = smoothed_signal[search_before:peak_idx]
                if len(before_segment) > 0:
                    cycle_start = search_before + np.argmin(before_segment)
                else:
                    cycle_start = 0
            else:
                # Use the minimum between previous peak and current peak
                between_peaks = smoothed_signal[peaks[i-1]:peak_idx]
                if len(between_peaks) > 0:
                    cycle_start = peaks[i-1] + np.argmin(between_peaks)
                else:
                    cycle_start = peaks[i-1]
            
            # Find the minimum after the peak (end of cycle)
            if i == len(peaks) - 1:
                # For last peak, use end or find minimum after peak
                after_segment = smoothed_signal[peak_idx:search_after]
                if len(after_segment) > 0:
                    cycle_end = peak_idx + np.argmin(after_segment)
                else:
                    cycle_end = len(smoothed_signal) - 1
            else:
                # Use the minimum between current peak and next peak
                between_peaks = smoothed_signal[peak_idx:peaks[i+1]]
                if len(between_peaks) > 0:
                    cycle_end = peak_idx + np.argmin(between_peaks)
                else:
                    cycle_end = peaks[i+1]
            
            # Find diastolic valley (minimum in the cycle)
            cycle_segment = smoothed_signal[cycle_start:cycle_end+1]
            if len(cycle_segment) > 0:
                diastolic_valley = cycle_start + np.argmin(cycle_segment)
            else:
                diastolic_valley = cycle_start
            
            cycle_info = {
                'cycle_number': i + 1,
                'cycle_start_idx': int(cycle_start),
                'cycle_end_idx': int(cycle_end),
                'systolic_peak_idx': int(peak_idx),
                'diastolic_valley_idx': int(diastolic_valley),
                'cycle_duration': int(cycle_end - cycle_start),
                'systolic_peak_value': float(signal[peak_idx]),
                'diastolic_valley_value': float(signal[diastolic_valley]),
                'pulse_amplitude': float(signal[peak_idx] - signal[diastolic_valley])
            }
            
            cycles.append(cycle_info)
        
        return cycles
    
    def plot_waveform(self, signal, cycles, output_path, csv_filename):
        """Create and save plot of the heart rate waveform with detected cycles"""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Plot original signal
        ax1.plot(signal, 'b-', linewidth=1, label='Minor Axis Signal')
        ax1.set_xlabel('Sample Index')
        ax1.set_ylabel('Minor Axis Value')
        ax1.set_title(f'Heart Rate Waveform - {csv_filename}')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # Plot with cycle annotations
        ax2.plot(signal, 'b-', linewidth=1, alpha=0.7, label='Signal')
        
        # Mark cycles
        for cycle in cycles:
            # Mark cycle boundaries
            ax2.axvline(cycle['cycle_start_idx'], color='green', 
                       linestyle='--', alpha=0.5, linewidth=1)
            ax2.axvline(cycle['cycle_end_idx'], color='red', 
                       linestyle='--', alpha=0.5, linewidth=1)
            
            # Mark systolic peak
            ax2.plot(cycle['systolic_peak_idx'], 
                    cycle['systolic_peak_value'], 
                    'r*', markersize=10, label='Systolic Peak' if cycle['cycle_number'] == 1 else '')
            
            # Mark diastolic valley
            ax2.plot(cycle['diastolic_valley_idx'], 
                    cycle['diastolic_valley_value'], 
                    'gv', markersize=8, label='Diastolic Valley' if cycle['cycle_number'] == 1 else '')
        
        ax2.set_xlabel('Sample Index')
        ax2.set_ylabel('Minor Axis Value')
        ax2.set_title(f'Detected Heart Rate Cycles (n={len(cycles)})')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def process_csv_file(self, csv_path):
        """Process a single CSV file"""
        print(f"\nProcessing: {csv_path.name}")
        
        try:
            # Read CSV file
            df = pd.read_csv(csv_path)
            
            # Check if Minor Axis column exists
            if 'Minor Axis' not in df.columns:
                print(f"  Warning: 'Minor Axis' column not found in {csv_path.name}")
                print(f"  Available columns: {', '.join(df.columns)}")
                return
            
            # Extract Minor Axis data
            signal = df['Minor Axis'].values
            
            if len(signal) == 0:
                print(f"  Warning: No data in Minor Axis column")
                return
            
            print(f"  Signal length: {len(signal)} samples")
            
            # Compute derivatives
            first_deriv, second_deriv = self.compute_derivatives(signal)
            
            # Detect cycles
            cycles = self.detect_cycles(signal, first_deriv, second_deriv)
            print(f"  Detected {len(cycles)} heart rate cycles")
            
            # Create output paths
            output_dir = csv_path.parent
            base_name = csv_path.stem
            
            # Save plot
            plot_path = output_dir / f"{base_name}.png"
            self.plot_waveform(signal, cycles, plot_path, csv_path.name)
            print(f"  Plot saved: {plot_path.name}")
            
            # Save cycles data
            if cycles:
                cycles_df = pd.DataFrame(cycles)
                cycles_csv_path = output_dir / f"{base_name}_hrcycles.csv"
                cycles_df.to_csv(cycles_csv_path, index=False)
                print(f"  Cycles data saved: {cycles_csv_path.name}")
            else:
                print(f"  No cycles detected, skipping cycle CSV creation")
            
        except Exception as e:
            print(f"  Error processing {csv_path.name}: {str(e)}")
    
    def run(self):
        """Main execution method"""
        print(f"Starting Heart Rate Waveform Analysis")
        print(f"Main path: {self.main_path}")
        print("="*60)
        
        csv_files = self.find_csv_files()
        
        if not csv_files:
            print("No CSV files found in the specified directory and subdirectories")
            return
        
        print(f"Found {len(csv_files)} CSV file(s) to process\n")
        
        for csv_file in csv_files:
            self.process_csv_file(csv_file)
        
        print("\n" + "="*60)
        print("Analysis complete!")


def main():
    """Main entry point"""
    # Set your main path here
    MAIN_PATH = '/Users/shounakgore/Documents/MIST/Robs_data'
    
    # You can also accept command line arguments
    import sys
    if len(sys.argv) > 1:
        MAIN_PATH = sys.argv[1]
    
    try:
        analyzer = HeartRateAnalyzer(MAIN_PATH)
        analyzer.run()
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())