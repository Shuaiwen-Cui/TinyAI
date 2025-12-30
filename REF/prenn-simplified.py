"""
This script is to preprocess the raw data signal before feeding it into the neural network. The function is able to preprocess the raw data signal based on the given parameters, and the function is to be called in the main script.

The key procedures include:

- time-frequency transformation using FFT to get power spectrum
- decimation (downsampling) the time domain data to reduce the data size
- combining the power spectrum and time domain data to get the data for the neural network

Author: Shuaiwen Cui
Date: May 18, 2024

Log:
-  May 18, 2024: initial version
-  Modified: Changed from Welch PSD to FFT, changed from Hilbert+resample to decimation

"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal  # for signal processing


def prenn(signal_input, dt, nperseg, output_length):
    '''
    
    INPUTS PARAMETERS:
    
    signal_input: numpy array, the raw data signal, each row is a channel, each column is a time point
    
    dt: float, the time interval between two consecutive points
    
    nperseg: int, (deprecated, kept for compatibility) not used in FFT method
    
    output_length: int, the desired output length of the preprocessed data
    
    OUTPUTS:
    
    signal_for_nn: numpy array, the preprocessed data for the neural network, each row is a channel, each column is a time point
    
    
    '''
    
    # ensure the output size is positive
    if output_length <= 0:
        raise ValueError('Output length must be positive')
    if not isinstance(output_length, int):
        raise ValueError('Output length must be an integer')
    
    # print input signal size
    # print('signal_input.shape = ', signal_input.shape)
    
    # ADAPTATION PROCESS
    input_length = signal_input.shape[1]
    num_channels = signal_input.shape[0]
    
    # FREQUENCY DOMAIN PROCESS - Using FFT instead of Welch
    # Compute FFT for each channel
    fft_result = np.fft.fft(signal_input, axis=1)
    
    # Calculate power spectrum: |FFT|^2
    # Take only positive frequencies (first half + DC component)
    n_fft = fft_result.shape[1]
    n_positive = n_fft // 2 + 1
    power_spectrum = np.abs(fft_result[:, :n_positive]) ** 2
    
    # Convert to dB scale
    eps = 1e-12
    psd = 10 * np.log10(power_spectrum + eps)
    
    # Normalize the power spectrum
    psd = (psd - np.mean(psd)) / (np.std(psd) + eps)
    
    # Replace NaN values with 0
    psd[np.isnan(psd)] = 0
    
    # Reshape to single row format (flatten all channels)
    psd = np.reshape(psd, (num_channels, -1))
    
    # len_psd: PSD takes half of output length
    len_psd = int(output_length / 2)
    
    # Resample the power spectrum to the desired length
    psd = signal.resample(psd, len_psd, axis=1)
    
    # TIME DOMAIN PROCESS - Direct decimation (downsampling without anti-aliasing filter)
    
    # len_ts: Time domain takes the remaining half of output length
    len_ts = output_length - len_psd
    
    # Calculate decimation factor
    decimation_factor = max(1, int(input_length / len_ts))
    
    # Direct decimation: simple downsampling by taking every Nth point
    if decimation_factor > 1:
        ts = signal_input[:, ::decimation_factor]
        # If decimated length doesn't match exactly, resample to target length
        if ts.shape[1] != len_ts:
            ts = signal.resample(ts, len_ts, axis=1)
    else:
        # If no decimation needed, just resample to target length
        ts = signal.resample(signal_input, len_ts, axis=1)
    
    # Normalize the time domain signal
    eps = 1e-12
    ts = (ts - np.mean(ts, axis=1, keepdims=True)) / (np.std(ts, axis=1, keepdims=True) + eps)
    
    # print('max abs ts' , np.max(np.abs(ts)))
    
    # RETURNING DATA PREPARATION
    
    # return the preprocessed data
    signal_for_nn = np.concatenate((ts, psd), axis=1)
    
    # print('signal_for_nn.shape = ', signal_for_nn.shape)
    
    return signal_for_nn

if __name__ == '__main__':
    signal_test = np.random.rand(1, 1000)
    dt = 0.01
    nperseg = 512
    output_length = 100
    signal_for_nn = prenn(signal_test, dt, nperseg, output_length)
    print(signal_for_nn.shape)
    
    # plot the preprocessed data
    plt.figure()
    plt.plot(signal_for_nn[0, :])
    plt.show()
 
    