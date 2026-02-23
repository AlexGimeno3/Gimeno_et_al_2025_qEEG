"""
This script takes a signal with artefact marked as NaN and applies preprocessing (i.e., detection of clean runs and filtering) to it to prepare for feature extraction.

To achieve this, the script first identifies "clean runs" in the data: that is, segments of signal that continuously contain no NaN values for a user-specified period of time (for this methodology, 20 secs). Shorter segments are marked as NaN. After this, for each clean run segment, bandpass and notch filtering (with padding) are applied. Then, multiple versions of the original file (bandpass + notch, original, and versions filtered to the alpha, delta, theta, and beta bands) are saved for feature extraction.
"""
import numpy as np
from scipy.signal import butter, iirnotch, filtfilt
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
utils_dir = os.path.join(current_dir, '..', 'utils')
sys.path.append(utils_dir)
from utils import config
vars_dict = config.get_vars_dict()
path = r'D:\utils'
sys.path.append(path)
from file_importing import import_pkl
import shutil
from copy import deepcopy

def bandpass_filter_signal(my_raw, passband):
    sampling_rate = my_raw.sampling_rate
    lowpass = passband[0]
    highpass = passband[1]
    order = vars_dict["bandpass_order"]

    def butter_bandpass(lowcut=lowpass, highcut=highpass, fs=sampling_rate, order=order):
        nyquist = 0.5 * fs  # Nyquist frequency
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = butter(order, [low, high], btype='band')
        return b, a

    def butter_bandpass_filter(data=my_raw.EEG_data, lowcut=lowpass, highcut=highpass, fs=sampling_rate, order=order):
        b, a = butter_bandpass(lowcut, highcut, fs, order=order)
        time_to_pad = 1/lowcut*3 #Per Analyzing Neural Time Series Data by Mike X Cohen, use 3 cycles of the lowest frequency to pad (page 77); this is time_to_pad in SECONDS
        n_to_pad = int(time_to_pad*fs) #Convert time into number of values
        data_padded = np.pad(data, n_to_pad, mode='reflect')
        y = filtfilt(b, a, data_padded) #Filtfilt to avoid phase disruptions
        y = y[n_to_pad:-n_to_pad] #Remove padding
        return y
    
    time_to_pad = 1/passband[0]*3 #Per Analyzing Neural Time Series Data by Mike X Cohen, use 3 cycles of the lowest frequency to pad (page 77); this is time_to_pad in SECONDS
    n_to_pad = int(time_to_pad*my_raw.sampling_rate) #Convert time into number of values
    
    for start, length in zip(my_raw.clean_runs, my_raw.clean_runs_lengths):
        data_to_filter = my_raw.EEG_data[start:start+length]
        data_padded = np.pad(data_to_filter, n_to_pad, mode='reflect')
        filtered_segment = butter_bandpass_filter(data=data_padded)
        filtered_segment = filtered_segment[n_to_pad:-n_to_pad] #Remove padding
        if len(data_to_filter) != len(filtered_segment):
            raise ValueError("The length of the EEG data segment and the filtered segment should be the same.")
        my_raw.EEG_data[start:start+length] = filtered_segment
    
    my_raw.add_change_log(f"Data bandpass filtered to the range {passband} Hz with a Butterworth filter of order {order} and a sampling rate of {sampling_rate} Hz.")
    return my_raw

def notch_filter_signal(my_raw):
    """
    Code to create and apply a notch filter to the my_raw object of interest.
    
    Inputs:
    - my_raw (alex_raw object): object whose data we want to notch filter

    Outputs:
    - my_raw (alex_raw object): returns the alex_raw object with the updated EEG_data array
    """
    notch_frequency = vars_dict["notch_frequency"]
    q_factor = vars_dict["notch_q"]
    
    def iir_notch_filter(data, notch_freq, quality_factor, fs):
        b, a = iirnotch(notch_freq / (fs / 2), quality_factor)
        return filtfilt(b, a, data)
    
    data_init = np.copy(my_raw.EEG_data)
    time_to_pad = 1/notch_frequency*3
    n_to_pad = int(time_to_pad*my_raw.sampling_rate)
    
    for start, length in zip(my_raw.clean_runs, my_raw.clean_runs_lengths):
        data_to_filter = my_raw.EEG_data[start:start+length]
        data_padded = np.pad(data_to_filter, n_to_pad, mode='reflect')
        filtered_segment = iir_notch_filter(data=data_padded, notch_freq=notch_frequency, 
                                         quality_factor=q_factor, fs=my_raw.sampling_rate)
        filtered_segment = filtered_segment[n_to_pad:-n_to_pad]
        if len(data_to_filter) != len(filtered_segment):
            raise ValueError("The length of the EEG data segment and the filtered segment should be the same.")
        my_raw.EEG_data[start:start+length] = filtered_segment

    if np.array_equal(my_raw.EEG_data, data_init):
        raise ValueError("After notch filtering, there was no change to the data.")
    
    return my_raw

def preprocess(ar_obj):
    """
    Function that applies the preprocessing pipeline to a given signal. This includes clean-run detection and filtering.

    Inputs:
    - ar_obj (alex_raw_efficient object): the artefact-reject alex_raw_efficient EEG object

    Outputs:
    List of alex_raw_efficient objects in the format [notch_filtered, delta, theta, alpha, beta, trimmed_original]
    
    """
    window_size = vars_dict["min_seg_length"]

    # Step 1: Initialize important variables
    EEG_data = ar_obj.EEG_data

    # Step 2: Clean Run Detection Algorithm
    # ====================================
    # Identify continuous segments of valid (non-NaN) data for filtering
    
    # Create boolean mask: True for valid data, False for NaN artifacts
    valid_data = ~np.isnan(EEG_data)
    # Detect transitions between valid and invalid data
    # diff() identifies boundaries: 1 = NaN→valid, -1 = valid→NaN
    transitions = np.diff(valid_data.astype(int))

    # Extract run boundaries from transition points
    run_starts = np.where(transitions == 1)[0] + 1
    run_ends = np.where(transitions == -1)[0] + 1
    # Handle edge cases: runs that start/end at signal boundaries
    if valid_data[0]: # Signal starts with valid data
        run_starts = np.insert(run_starts, 0, 0)
    if valid_data[-1]: # Signal ends with valid data  
        run_ends = np.append(run_ends, len(valid_data))
    # Calculate run lengths for minimum segment filtering
    run_lengths = run_ends - run_starts
    # Convert short runs to NaN
    for start, length in zip(run_starts, run_lengths):
        if length < window_size*ar_obj.sampling_rate:
            EEG_data[start:start+length] = np.nan
    # Recalculate runs after converting short segments to NaN
    valid_data = ~np.isnan(EEG_data)
    transitions = np.diff(valid_data.astype(int))
    run_starts = np.where(transitions == 1)[0] + 1
    run_ends = np.where(transitions == -1)[0] + 1
    # Handle edge cases again
    if valid_data[0]:
        run_starts = np.insert(run_starts, 0, 0)
    if valid_data[-1]:
        run_ends = np.append(run_ends, len(valid_data))
        
    # Calculate final run lengths
    clean_runs = run_starts
    clean_runs_lengths = run_ends - run_starts
    # Add attributes to ar_obj
    ar_obj.EEG_data = EEG_data
    ar_obj.clean_runs = clean_runs
    ar_obj.clean_runs_lengths = clean_runs_lengths
    # Apply filters
    bandpassed_obj = bandpass_filter_signal(deepcopy(ar_obj), vars_dict["full_range"])
    notch_obj = notch_filter_signal(deepcopy(bandpassed_obj))
    delta_obj = bandpass_filter_signal(deepcopy(ar_obj), vars_dict["delta_range"])
    theta_obj = bandpass_filter_signal(deepcopy(ar_obj), vars_dict["theta_range"])
    alpha_obj = bandpass_filter_signal(deepcopy(ar_obj), vars_dict["alpha_range"])
    beta_obj = bandpass_filter_signal(deepcopy(ar_obj), vars_dict["beta_range"])
    return [notch_obj, delta_obj, theta_obj, alpha_obj, beta_obj, ar_obj]
     
def iterate_preprocess(save_base_dir):
    """
    Function that iterates through all _ar files matching specific number patterns and applies preprocessing steps
    """
    _ar_dir = os.path.join(os.path.split(save_base_dir)[0], r"2_artefact_rejected", r"artefact_rejected_files")

    # Clear directories if requested
    directories_to_clear = [
        save_base_dir + r"\preprocessed_files_delta",
        save_base_dir + r"\preprocessed_files_theta",
        save_base_dir + r"\preprocessed_files_alpha",
        save_base_dir + r"\preprocessed_files_beta",
        save_base_dir + r"\preprocessed_files_original",
        save_base_dir + r"\preprocessed_files"
    ]
    
    for directory in directories_to_clear:
        os.makedirs(directory, exist_ok=True)
    
    for preprocessed_file_dir in directories_to_clear:
        if not os.path.exists(preprocessed_file_dir):
            continue
        for filename in os.listdir(preprocessed_file_dir):
            file_path = os.path.join(preprocessed_file_dir, filename)
            try:
                if os.path.isfile(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Failed to delete {file_path}. Reason: {e}")



    # Iterate over artefact rejected files
    for _ar_file in os.listdir(_ar_dir):
        print(f"Processing {_ar_file}...")
        if _ar_file.endswith('.pkl'):
            import_path = os.path.join(_ar_dir, _ar_file)
            _ar_obj = import_pkl(full_file_path=import_path, parts_or_path="path")
            processed_arr = preprocess(_ar_obj)
            
            if processed_arr is not None:
                # Save processed objects (rest of the code remains the same)
                notch_obj = processed_arr[0]
                notch_obj.save_as_easy(save_base_dir + r"\preprocessed_files", '_pp')
                del notch_obj
                
                delta_obj = processed_arr[1]
                delta_obj.save_as_easy(save_base_dir + r'\preprocessed_files_delta', "_ppd")
                del delta_obj
                
                theta_obj = processed_arr[2]
                theta_obj.save_as_easy(save_base_dir + r'\preprocessed_files_theta', "_ppt")
                del theta_obj
                
                alpha_obj = processed_arr[3]
                alpha_obj.save_as_easy(save_base_dir + r'\preprocessed_files_alpha', "_ppa")
                del alpha_obj
                
                beta_obj = processed_arr[4]
                beta_obj.save_as_easy(save_base_dir + r'\preprocessed_files_beta', "_ppb")
                del beta_obj
                
                trimmed_obj = processed_arr[5]
                trimmed_obj.save_as_easy(save_base_dir + r'\preprocessed_files_original', "_ppo")
                del trimmed_obj
            else: #Case where all data was artefact
                continue