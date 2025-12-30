"""
Main program for structural response simulation under different event excitations.
This program creates a structural model and simulates responses to four types of events:
1. Ambient Vibration
2. Impact
3. Earthquake
4. Strong Wind

Each simulation generates a 2x4 subplot showing structural responses:
- Row 1: Time domain signals for all four events
- Row 2: PSD (Welch method) for all four events

Author: Based on SIM folder structure
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

# Import modules from the same directory
from newmark_beta import newmark_beta
import ambient_vibration
import impact
import earthquake
import strongwind

# Set font to Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 10

# ============================================================================
# SYSTEM PARAMETERS
# ============================================================================
# Number of degrees of freedom
nDOF = 10

# Time step - 100 Hz sampling rate
dt = 0.01  # seconds (100 Hz sampling rate)

# System parameters - 10-DOF shear building model
# Masses (kg) for each floor (from bottom to top)
m = np.ones(nDOF) * 29.13 * 1000  # Convert to kg (default from model_build.py)

# Stiffnesses (N/m) for each floor
k = np.ones(nDOF) * 1190e3  # 1190 kN/m = 1190e3 N/m (default from model_build.py)

# Modal damping ratios (uniform damping ratio)
zeta = 0.00097  # Default from model_build.py
zeta_modal = np.ones(nDOF) * zeta  # Convert to modal damping array

# Signal length - use 60 seconds
signal_length = int(60.0 / dt)  # 60 seconds at 100 Hz = 6000 samples

def simulate_event_response(excitation, nDOF, m, k, zeta_modal, dt, signal_length, is_ground_motion=True):
    """
    Simulate structural response to a given excitation.
    
    Parameters:
    -----------
    excitation: numpy array
        Excitation signal [nDOF x signal_length] or [signal_length] for ground motion
    nDOF: int
        Number of degrees of freedom
    m: array
        Mass values
    k: array
        Stiffness values
    zeta_modal: array
        Modal damping ratios
    dt: float
        Time step
    signal_length: int
        Signal length
    is_ground_motion: bool
        True if excitation is ground motion (1D), False if force (2D)
    
    Returns:
    --------
    response: newmark_beta object
        Structural response object
    max_response: float
        Maximum absolute acceleration response (m/s²)
    """
    
    # Convert excitation to force matrix
    if is_ground_motion:
        # Ground motion (earthquake, ambient vibration, impact) - apply to all floors
        # For ground motion, force = -M * ground_acceleration (inertial force)
        force = np.zeros((nDOF, signal_length))
        for i in range(nDOF):
            force[i, :] = -m[i] * excitation
    else:
        # Multi-DOF excitation (strong wind) - already in force format [nDOF x signal_length]
        # Ensure it matches signal_length
        if excitation.shape[1] != signal_length:
            # Pad or truncate
            if excitation.shape[1] < signal_length:
                pad_length = signal_length - excitation.shape[1]
                excitation = np.pad(excitation, ((0, 0), (0, pad_length)), mode='constant')
            else:
                excitation = excitation[:, :signal_length]
        force = excitation
    
    # Number of time steps
    nt = signal_length
    
    # Create Newmark-Beta solver
    nm = newmark_beta(m, k, zeta_modal=zeta_modal, nt=nt, dt=dt, force=force)
    
    # Calculate maximum absolute acceleration response (top floor)
    top_floor = nDOF - 1
    max_response = np.max(np.abs(nm.a[top_floor, :]))
    
    return nm, max_response

def calculate_psd(acceleration, fs, nperseg=2048):
    """
    Calculate PSD using Welch's method.
    
    Parameters:
    -----------
    acceleration: numpy array
        Acceleration time history
    fs: float
        Sampling frequency
    nperseg: int
        Length of each segment for Welch method
    
    Returns:
    --------
    freq: numpy array
        Frequency vector
    psd_db: numpy array
        PSD in dB scale
    """
    noverlap = nperseg // 2  # 50% overlap
    
    freq, psd = welch(acceleration, 
                      fs=fs, 
                      nperseg=nperseg,
                      noverlap=noverlap,
                      window='hann',
                      scaling='density',
                      average='mean')
    
    # Convert PSD to dB scale
    eps = 1e-12
    psd_db = 10 * np.log10(psd + eps)
    
    return freq, psd_db

def plot_responses(ambient_nm, impact_nm, earthquake_nm, strongwind_nm,
                   ambient_max, impact_max, earthquake_max, strongwind_max):
    """
    Plot 2x4 subplot showing structural responses to all four events.
    Row 1: Time domain signals
    Row 2: PSD (Welch method)
    
    Parameters:
    -----------
    ambient_nm, impact_nm, earthquake_nm, strongwind_nm: newmark_beta objects
        Structural response objects for each event
    ambient_max, impact_max, earthquake_max, strongwind_max: float
        Maximum absolute acceleration responses for each event
    """
    
    # Create figure with 2x4 subplots
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('Structural Response to Different Event Excitations (10DOF Model)', 
                 fontsize=14, fontweight='bold', fontfamily='Times New Roman')
    
    # Time vector (use first response object's time)
    time = ambient_nm.t.flatten()
    top_floor = nDOF - 1
    fs = 1 / dt  # Sampling frequency
    
    # Event names and colors
    event_names = ['Ambient Vibration', 'Impact', 'Earthquake', 'Strong Wind']
    event_colors = ['b', 'r', 'g', 'm']
    responses = [ambient_nm, impact_nm, earthquake_nm, strongwind_nm]
    max_responses = [ambient_max, impact_max, earthquake_max, strongwind_max]
    
    # Row 1: Time domain signals
    for i, (nm, max_resp, name, color) in enumerate(zip(responses, max_responses, event_names, event_colors)):
        ax = axes[0, i]
        acceleration = nm.a[top_floor, :]
        ax.plot(time, acceleration, color=color, linewidth=0.8)
        ax.set_xlabel('Time (s)', fontfamily='Times New Roman')
        ax.set_ylabel('Acceleration (m/s²)', fontfamily='Times New Roman')
        ax.set_title(f'{name}\nMax: {max_resp:.4f} m/s² ({max_resp/9.81:.4f} g)', 
                     fontfamily='Times New Roman', fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Adjust time range based on event type
        if i == 0:  # Ambient Vibration
            ax.set_xlim(0, min(10, time[-1]))
        elif i == 1:  # Impact
            ax.set_xlim(0, min(15, time[-1]))  # Show longer to see decay
        else:  # Earthquake and Strong Wind
            ax.set_xlim(0, time[-1])
    
    # Row 2: PSD (Welch method)
    for i, (nm, name, color) in enumerate(zip(responses, event_names, event_colors)):
        ax = axes[1, i]
        acceleration = nm.a[top_floor, :]
        freq, psd_db = calculate_psd(acceleration, fs)
        ax.plot(freq, psd_db, color=color, linewidth=1.2)
        ax.set_xlabel('Frequency (Hz)', fontfamily='Times New Roman')
        ax.set_ylabel('PSD (dB/Hz)', fontfamily='Times New Roman')
        ax.set_title(f'{name} - PSD', fontfamily='Times New Roman', fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 10)  # Show 0-10 Hz frequency range
    
    plt.tight_layout()
    plt.show()

def main():
    """
    Main function: Generate and plot structural responses to all four events.
    """
    
    print("=" * 70)
    print("Structural Response Simulation - 10DOF Model")
    print("=" * 70)
    print("\nGenerating structural responses to four event types:")
    print("  1. Ambient Vibration")
    print("  2. Impact")
    print("  3. Earthquake")
    print("  4. Strong Wind")
    print("=" * 70)
    
    # Generate excitations
    print("\nGenerating event excitations...")
    
    print("  - Generating ambient vibration...")
    # Ambient vibration: intensity between 0.001g and 0.03g
    intensity_g = np.random.uniform(0.001, 0.03)
    signal_intensity = intensity_g * 9.81  # Convert to m/s²
    ambient_excitation = ambient_vibration.ambient_vibration_gen(signal_length, signal_intensity)
    
    print("  - Generating impact...")
    # Impact: intensity between 0.3g and 5g
    impact_intensity_g = np.random.uniform(0.3, 5.0)
    impact_intensity = impact_intensity_g * 9.81  # Convert to m/s²
    impact_signal_std = 5.0
    impact_excitation = impact.impact_gen(signal_length, impact_intensity, impact_signal_std)
    
    print("  - Generating earthquake...")
    # Earthquake parameters
    eq_strength = 0.6
    eq_duration = 20.0  # seconds
    omegag = 15
    zetag = 0.6
    fac_time = 12.21
    pos_time1 = 0.1
    pos_time2 = 0.5
    earthquake_excitation = earthquake.earthquake_gen(
        signal_length, dt, eq_strength, eq_duration, omegag, zetag, fac_time, pos_time1, pos_time2)
    
    print("  - Generating strong wind...")
    # Strong wind: returns load (force) directly [nDOF x signal_length]
    strongwind_force = strongwind.strong_wind_gen(signal_length, nDOF, dt)
    
    # Simulate structural responses
    print("\nSimulating structural responses...")
    ambient_nm, ambient_max = simulate_event_response(
        ambient_excitation, nDOF, m, k, zeta_modal, dt, signal_length, is_ground_motion=True)
    
    impact_nm, impact_max = simulate_event_response(
        impact_excitation, nDOF, m, k, zeta_modal, dt, signal_length, is_ground_motion=True)
    
    earthquake_nm, earthquake_max = simulate_event_response(
        earthquake_excitation, nDOF, m, k, zeta_modal, dt, signal_length, is_ground_motion=True)
    
    strongwind_nm, strongwind_max = simulate_event_response(
        strongwind_force, nDOF, m, k, zeta_modal, dt, signal_length, is_ground_motion=False)
    
    # Print summary
    print("\nSimulation Summary:")
    print(f"    Ambient Vibration: Max response = {ambient_max:.4f} m/s² ({ambient_max/9.81:.4f} g)")
    print(f"    Impact: Max response = {impact_max:.4f} m/s² ({impact_max/9.81:.4f} g)")
    print(f"    Earthquake: Max response = {earthquake_max:.4f} m/s² ({earthquake_max/9.81:.4f} g)")
    print(f"    Strong Wind: Max response = {strongwind_max:.4f} m/s² ({strongwind_max/9.81:.4f} g)")
    
    # Plot results
    print("\nPlotting results...")
    plot_responses(ambient_nm, impact_nm, earthquake_nm, strongwind_nm,
                  ambient_max, impact_max, earthquake_max, strongwind_max)
    
    print("\nSimulation complete!")

if __name__ == '__main__':
    main()

