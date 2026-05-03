"""
===========================================================================
 Channel Models Module — Air-to-Ground Wireless Propagation Framework
===========================================================================
 Implements realistic wireless channel models for UAV-to-IoT communications:
   - Free-Space Path Loss (FSPL) with 3D Euclidean distance
   - Probabilistic Line-of-Sight (LoS) / Non-Line-of-Sight (NLoS) model
   - Rician fading for LoS-dominant air-to-ground links
   - Composite channel gain with small-scale and large-scale effects
   - Full interference-aware SINR computation engine

 Reference: 3GPP TR 36.777, ITU-R P.1410-5, Al-Hourani et al. (2014)
 Authors: IoT-UAV Research Group, IIIT Sri City
===========================================================================
"""

import numpy as np
from scipy.special import comb as nchoosek

# =========================================================================
# PHYSICAL LAYER CONSTANTS & ENVIRONMENT PARAMETERS
# =========================================================================

# Carrier frequency and wavelength
CARRIER_FREQ_GHZ = 2.0                           # f_c: Operating frequency (GHz)
CARRIER_FREQ_HZ = CARRIER_FREQ_GHZ * 1e9         # Convert to Hz
SPEED_OF_LIGHT = 3e8                              # c: Speed of light (m/s)
WAVELENGTH = SPEED_OF_LIGHT / CARRIER_FREQ_HZ    # lambda: Carrier wavelength (m)

# Environment-dependent parameters for LoS probability model
# (Urban environment — Al-Hourani et al.)
ALPHA_ENV = 9.61     # alpha: Environment constant (urban)
BETA_ENV = 0.16      # beta: Environment constant (urban)

# Excess path loss parameters (dB)
ETA_LOS = 1.0        # eta_LoS: Additional attenuation for LoS links (dB)
ETA_NLOS = 20.0      # eta_NLoS: Additional attenuation for NLoS links (dB)

# Rician K-factor for air-to-ground LoS-dominant links
RICIAN_K_FACTOR = 15.0   # K: Rician K-factor (linear scale)


# =========================================================================
# PATH LOSS MODELS
# =========================================================================

def compute_3d_distance(device_pos_2d, uav_pos_2d, uav_altitude):
    """
    Compute 3D Euclidean distance between a ground IoT device and a UAV.
    
    Parameters:
        device_pos_2d : ndarray (2,) — [x, y] ground device coordinates (m)
        uav_pos_2d    : ndarray (2,) — [x, y] UAV horizontal coordinates (m)
        uav_altitude  : float — UAV flight altitude above ground (m)
        
    Returns:
        d_3d : float — 3D Euclidean distance (m)
    """
    horizontal_dist = np.linalg.norm(device_pos_2d - uav_pos_2d)
    d_3d = np.sqrt(horizontal_dist**2 + uav_altitude**2)
    return max(d_3d, 1.0)  # Floor at 1m to prevent numerical singularity


def compute_elevation_angle(device_pos_2d, uav_pos_2d, uav_altitude):
    """
    Compute the elevation angle (theta) from the ground device to the UAV.
    
    theta = arctan(H / r_horizontal)
    
    Parameters:
        device_pos_2d : ndarray (2,) — Ground device position
        uav_pos_2d    : ndarray (2,) — UAV horizontal position
        uav_altitude  : float — UAV altitude (m)
        
    Returns:
        theta_deg : float — Elevation angle in degrees [0, 90]
    """
    horizontal_dist = np.linalg.norm(device_pos_2d - uav_pos_2d)
    horizontal_dist = max(horizontal_dist, 0.1)  # Prevent division by zero
    theta_rad = np.arctan2(uav_altitude, horizontal_dist)
    return np.degrees(theta_rad)


def free_space_path_loss(distance_3d):
    """
    Compute Free-Space Path Loss (FSPL) in dB.
    
    FSPL(dB) = 20*log10(d) + 20*log10(f) + 20*log10(4*pi/c)
    
    Parameters:
        distance_3d : float — 3D link distance (m)
        
    Returns:
        fspl_db : float — Path loss in dB
    """
    if distance_3d <= 0:
        return 0.0
    fspl_db = 20 * np.log10(distance_3d) + 20 * np.log10(CARRIER_FREQ_HZ) \
              + 20 * np.log10(4 * np.pi / SPEED_OF_LIGHT)
    return fspl_db


def los_probability(device_pos_2d, uav_pos_2d, uav_altitude):
    """
    Compute the probability of Line-of-Sight (LoS) between ground device
    and UAV using the modified ITU/Al-Hourani sigmoid model.
    
    P_LoS(theta) = 1 / (1 + alpha * exp(-beta * (theta - alpha)))
    
    Parameters:
        device_pos_2d : ndarray (2,) — Ground device position
        uav_pos_2d    : ndarray (2,) — UAV horizontal position  
        uav_altitude  : float — UAV altitude (m)
        
    Returns:
        p_los : float — LoS probability in [0, 1]
    """
    theta = compute_elevation_angle(device_pos_2d, uav_pos_2d, uav_altitude)
    p_los = 1.0 / (1.0 + ALPHA_ENV * np.exp(-BETA_ENV * (theta - ALPHA_ENV)))
    return np.clip(p_los, 0.0, 1.0)


def composite_path_loss_db(device_pos_2d, uav_pos_2d, uav_altitude):
    """
    Compute the expected (probabilistic) composite path loss in dB,
    incorporating both LoS and NLoS contributions.
    
    PL_composite = P_LoS * (FSPL + eta_LoS) + P_NLoS * (FSPL + eta_NLoS)
    
    Parameters:
        device_pos_2d : ndarray (2,)
        uav_pos_2d    : ndarray (2,)
        uav_altitude  : float
        
    Returns:
        pl_db : float — Composite path loss (dB)
    """
    d_3d = compute_3d_distance(device_pos_2d, uav_pos_2d, uav_altitude)
    fspl = free_space_path_loss(d_3d)
    p_los = los_probability(device_pos_2d, uav_pos_2d, uav_altitude)
    p_nlos = 1.0 - p_los
    
    # Weighted average of LoS and NLoS path loss contributions
    pl_db = p_los * (fspl + ETA_LOS) + p_nlos * (fspl + ETA_NLOS)
    return pl_db


# =========================================================================
# SMALL-SCALE FADING MODELS
# =========================================================================

def rician_fading_gain(num_samples=1, k_factor=RICIAN_K_FACTOR):
    """
    Generate Rician fading channel gain samples.
    
    The Rician distribution models LoS-dominant channels where there exists
    a strong direct path component alongside scattered multipath components.
    
    |h|^2 follows a non-central chi-squared distribution.
    
    Parameters:
        num_samples : int — Number of independent fading realizations
        k_factor    : float — Rician K-factor (ratio of LoS to scattered power)
        
    Returns:
        fading_gain : ndarray — Channel power gain samples (linear scale)
    """
    # Decompose into LoS (deterministic) and scattered (random) components
    los_amplitude = np.sqrt(k_factor / (k_factor + 1))
    scatter_std = np.sqrt(1.0 / (2 * (k_factor + 1)))
    
    # Complex channel coefficient: h = h_LoS + h_scatter
    h_real = los_amplitude + scatter_std * np.random.randn(num_samples)
    h_imag = scatter_std * np.random.randn(num_samples)
    
    # Channel power gain |h|^2
    fading_gain = h_real**2 + h_imag**2
    return fading_gain


def rayleigh_fading_gain(num_samples=1):
    """
    Generate Rayleigh fading channel gain samples (NLoS scenario).
    
    |h|^2 is exponentially distributed with unit mean.
    
    Parameters:
        num_samples : int — Number of samples
        
    Returns:
        fading_gain : ndarray — Channel power gain samples
    """
    h_real = np.random.randn(num_samples) / np.sqrt(2)
    h_imag = np.random.randn(num_samples) / np.sqrt(2)
    fading_gain = h_real**2 + h_imag**2
    return fading_gain


# =========================================================================
# COMPOSITE CHANNEL GAIN COMPUTATION
# =========================================================================

def compute_channel_gain(device_pos_2d, uav_pos_2d, uav_altitude, 
                         include_fading=True):
    """
    Compute the complete channel power gain between a ground device and UAV,
    incorporating large-scale path loss and optional small-scale fading.
    
    g_{i,j} = |h|^2 / PL_linear
    
    Parameters:
        device_pos_2d  : ndarray (2,)
        uav_pos_2d     : ndarray (2,)
        uav_altitude   : float
        include_fading  : bool — Whether to include Rician fading realization
        
    Returns:
        channel_gain : float — Composite channel power gain (linear scale)
    """
    # Large-scale: composite path loss (LoS + NLoS weighted)
    pl_db = composite_path_loss_db(device_pos_2d, uav_pos_2d, uav_altitude)
    pl_linear = 10 ** (pl_db / 10.0)
    
    # Small-scale: Rician fading (LoS-dominant air-to-ground link)
    if include_fading:
        p_los = los_probability(device_pos_2d, uav_pos_2d, uav_altitude)
        if np.random.rand() < p_los:
            fading = rician_fading_gain(num_samples=1, k_factor=RICIAN_K_FACTOR)[0]
        else:
            fading = rayleigh_fading_gain(num_samples=1)[0]
    else:
        fading = 1.0  # No fading — deterministic path loss only
    
    channel_gain = fading / pl_linear
    return channel_gain


def compute_channel_gain_matrix(devices, uavs, uav_altitude, include_fading=True):
    """
    Compute the full N_devices x N_UAVs channel gain matrix.
    
    G[i][j] = channel gain between device i and UAV j
    
    Parameters:
        devices       : ndarray (N, 2) — Ground device positions
        uavs          : ndarray (M, 2) — UAV positions
        uav_altitude  : float — Common UAV altitude
        include_fading : bool
        
    Returns:
        G : ndarray (N, M) — Channel gain matrix
    """
    n_devices = len(devices)
    n_uavs = len(uavs)
    G = np.zeros((n_devices, n_uavs))
    
    for i in range(n_devices):
        for j in range(n_uavs):
            G[i][j] = compute_channel_gain(
                devices[i], uavs[j], uav_altitude, include_fading
            )
    return G


# =========================================================================
# SINR COMPUTATION ENGINE
# =========================================================================

def compute_sinr(device_idx, associated_uav, device_power, 
                 all_powers, all_associations, channel_gains,
                 device_channels, noise_power):
    """
    Compute the Signal-to-Interference-plus-Noise Ratio (SINR) for a 
    specific device on its uplink to the associated UAV.
    
    SINR_i = (p_i * g_{i,j}) / (sum_{k!=i, same channel} p_k * g_{k,j} + sigma^2)
    
    Parameters:
        device_idx      : int — Index of the target device
        associated_uav  : int — Index of the associated UAV
        device_power    : float — Transmit power of the target device (W)
        all_powers      : ndarray (N,) — All device transmit powers
        all_associations: ndarray (N,) — UAV association indices for all devices
        channel_gains   : ndarray (N, M) — Full channel gain matrix
        device_channels : ndarray (N,) — Channel assignment for each device
        noise_power     : float — Noise power sigma^2 (W)
        
    Returns:
        sinr_linear : float — SINR in linear scale
    """
    # Desired signal power
    signal_power = device_power * channel_gains[device_idx, associated_uav]
    
    # Co-channel interference aggregation
    interference = 0.0
    my_channel = device_channels[device_idx]
    
    for k in range(len(all_powers)):
        if k == device_idx:
            continue
        # Only same-channel devices contribute interference
        if device_channels[k] == my_channel:
            # Interference received at the same UAV
            interference += all_powers[k] * channel_gains[k, associated_uav]
    
    # SINR computation
    sinr_linear = signal_power / (interference + noise_power)
    return sinr_linear


def compute_all_sinr(all_powers, all_associations, channel_gains,
                     device_channels, noise_power):
    """
    Compute SINR for all devices in the network.
    
    Parameters:
        all_powers       : ndarray (N,)
        all_associations : ndarray (N,)
        channel_gains    : ndarray (N, M)
        device_channels  : ndarray (N,)
        noise_power      : float
        
    Returns:
        sinr_all : ndarray (N,) — SINR values for all devices (linear)
    """
    n_devices = len(all_powers)
    sinr_all = np.zeros(n_devices)
    
    for i in range(n_devices):
        sinr_all[i] = compute_sinr(
            device_idx=i,
            associated_uav=int(all_associations[i]),
            device_power=all_powers[i],
            all_powers=all_powers,
            all_associations=all_associations,
            channel_gains=channel_gains,
            device_channels=device_channels,
            noise_power=noise_power
        )
    return sinr_all


def sinr_to_db(sinr_linear):
    """Convert SINR from linear scale to dB."""
    return 10 * np.log10(np.maximum(sinr_linear, 1e-20))


def db_to_linear(db_value):
    """Convert dB value to linear scale."""
    return 10 ** (db_value / 10.0)
