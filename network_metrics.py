"""
===========================================================================
 Network Metrics Module — Performance Evaluation Framework
===========================================================================
 Implements comprehensive performance evaluation metrics for UAV-assisted
 IoT communication systems.
 Authors: IoT-UAV Research Group, IIIT Sri City
===========================================================================
"""

import numpy as np
from channel_models import compute_all_sinr, sinr_to_db


def total_transmit_power(device_powers):
    """Compute aggregate transmit power: P_total = sum p_i"""
    return np.sum(device_powers)

def average_transmit_power(device_powers):
    """Per-device average transmit power."""
    return np.mean(device_powers)

def power_variance(device_powers):
    """Variance of transmit power across devices."""
    return np.var(device_powers)

def power_cdf(device_powers):
    """Compute CDF of device powers."""
    power_sorted = np.sort(device_powers)
    cdf_values = np.arange(1, len(power_sorted) + 1) / len(power_sorted)
    return power_sorted, cdf_values

def coverage_probability(sinr_values, sinr_threshold_linear):
    """Fraction of devices achieving SINR >= threshold."""
    covered = np.sum(sinr_values >= sinr_threshold_linear)
    return covered / len(sinr_values)

def outage_probability(sinr_values, sinr_threshold_linear):
    """Fraction of devices below SINR threshold."""
    return 1.0 - coverage_probability(sinr_values, sinr_threshold_linear)

def per_uav_coverage(sinr_values, associations, num_uavs, sinr_threshold):
    """Coverage probability per UAV serving cluster."""
    coverage_per_uav = np.zeros(num_uavs)
    for j in range(num_uavs):
        mask = (associations == j)
        if np.sum(mask) > 0:
            coverage_per_uav[j] = np.mean(sinr_values[mask] >= sinr_threshold)
    return coverage_per_uav

def average_sinr_db(sinr_values):
    """Average SINR in dB."""
    return np.mean(sinr_to_db(sinr_values))

def median_sinr_db(sinr_values):
    """Median SINR in dB."""
    return np.median(sinr_to_db(sinr_values))

def sinr_percentile(sinr_values, percentile):
    """P-th percentile of SINR distribution (dB)."""
    return np.percentile(sinr_to_db(sinr_values), percentile)

def sinr_cdf(sinr_values):
    """CDF of SINR values in dB."""
    sinr_db = sinr_to_db(sinr_values)
    sinr_sorted = np.sort(sinr_db)
    cdf = np.arange(1, len(sinr_sorted) + 1) / len(sinr_sorted)
    return sinr_sorted, cdf

def jains_fairness_index(values):
    """
    Jain's Fairness Index: J(x) = (sum x_i)^2 / (N * sum x_i^2)
    J=1 is perfect fairness; J=1/N is worst-case.
    """
    values = np.array(values, dtype=float)
    values = values[values > 0]
    if len(values) == 0:
        return 0.0
    numerator = np.sum(values) ** 2
    denominator = len(values) * np.sum(values ** 2)
    return numerator / denominator if denominator > 0 else 0.0

def max_min_ratio(values):
    """Max-min ratio as a disparity metric."""
    values = np.array(values, dtype=float)
    values = values[values > 0]
    if len(values) == 0:
        return float('inf')
    return np.max(values) / np.min(values)

def spectral_efficiency(sinr_values, bandwidth_hz=1e6):
    """Shannon capacity: SE_i = log2(1 + SINR_i) bits/s/Hz"""
    se_per_device = np.log2(1 + sinr_values)
    return se_per_device, np.sum(se_per_device)

def energy_efficiency(sinr_values, device_powers, bandwidth_hz=1e6):
    """Energy efficiency: EE = sum R_i / sum P_i (bits/Joule)"""
    rates = bandwidth_hz * np.log2(1 + sinr_values)
    total_rate = np.sum(rates)
    total_power = np.sum(device_powers)
    if total_power <= 0:
        return 0.0
    return total_rate / total_power

def evaluate_network(device_powers, sinr_values, associations,
                     num_uavs, sinr_threshold, bandwidth_hz=1e6):
    """Generate comprehensive performance report as dict."""
    se_per_device, se_total = spectral_efficiency(sinr_values, bandwidth_hz)
    report = {
        'total_power_W': total_transmit_power(device_powers),
        'avg_power_W': average_transmit_power(device_powers),
        'power_variance': power_variance(device_powers),
        'coverage_probability': coverage_probability(sinr_values, sinr_threshold),
        'outage_probability': outage_probability(sinr_values, sinr_threshold),
        'per_uav_coverage': per_uav_coverage(sinr_values, associations,
                                              num_uavs, sinr_threshold),
        'avg_sinr_dB': average_sinr_db(sinr_values),
        'median_sinr_dB': median_sinr_db(sinr_values),
        '5th_percentile_sinr_dB': sinr_percentile(sinr_values, 5),
        '95th_percentile_sinr_dB': sinr_percentile(sinr_values, 95),
        'jains_fairness_sinr': jains_fairness_index(sinr_values),
        'jains_fairness_power': jains_fairness_index(device_powers),
        'max_min_power_ratio': max_min_ratio(device_powers),
        'total_spectral_efficiency': se_total,
        'avg_spectral_efficiency': np.mean(se_per_device),
        'energy_efficiency_bpJ': energy_efficiency(sinr_values, device_powers,
                                                    bandwidth_hz),
    }
    return report

def print_report(report):
    """Pretty-print the evaluation report."""
    print("\n" + "=" * 65)
    print("  NETWORK PERFORMANCE EVALUATION REPORT")
    print("=" * 65)
    print(f"\n  Total Transmit Power:     {report['total_power_W']:.6f} W")
    print(f"  Average Transmit Power:   {report['avg_power_W']:.8f} W")
    print(f"  Power Variance:           {report['power_variance']:.2e}")
    print(f"  Coverage Probability:     {report['coverage_probability']:.2%}")
    print(f"  Outage Probability:       {report['outage_probability']:.2%}")
    print(f"  Average SINR:             {report['avg_sinr_dB']:.2f} dB")
    print(f"  Median SINR:              {report['median_sinr_dB']:.2f} dB")
    print(f"  5th %ile SINR:            {report['5th_percentile_sinr_dB']:.2f} dB")
    print(f"  95th %ile SINR:           {report['95th_percentile_sinr_dB']:.2f} dB")
    print(f"  Jain's Fairness (SINR):   {report['jains_fairness_sinr']:.4f}")
    print(f"  Jain's Fairness (Power):  {report['jains_fairness_power']:.4f}")
    print(f"  Max/Min Power Ratio:      {report['max_min_power_ratio']:.2f}")
    print(f"  Total Spectral Eff.:      {report['total_spectral_efficiency']:.2f} bps/Hz")
    print(f"  Energy Efficiency:        {report['energy_efficiency_bpJ']:.2e} bits/J")
    print("=" * 65)
