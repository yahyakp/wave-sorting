"""
Synthetic time-series data generation for clustering demonstration.

Generates four distinct categories of time series:
1. Clean Oscillations: Sinusoidal waves with varying frequencies
2. Damped Oscillations: Exponentially decaying sinusoids
3. Amplitude Modulated: Carrier wave modulated by slower envelope
4. Outliers: Random walks, flat lines, or high-frequency noise
"""

import numpy as np
from typing import Optional, Tuple


def generate_synthetic_data(
    n_trials: int = 50,
    n_timepoints: int = 101,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate synthetic time-series data with four distinct, clusterable categories.

    Parameters
    ----------
    n_trials : int, default=50
        Total number of time series to generate (distributed equally across 4 categories)
    n_timepoints : int, default=101
        Length of each time series
    seed : int, optional
        Random seed for reproducibility

    Returns
    -------
    np.ndarray
        Array of shape (n_trials, n_timepoints) containing synthetic time series

    Categories
    ----------
    1. Low frequency oscillations (2 Hz) with noise
    2. High frequency oscillations (5 Hz) with noise
    3. Damped oscillations with noise
    4. Amplitude-modulated oscillations with noise
    """
    if seed is not None:
        np.random.seed(seed)

    # Allocate trials: ~47 for patterns, 3 for outliers
    n_outliers = 3
    n_pattern_trials = n_trials - n_outliers
    trials_per_category = n_pattern_trials // 4

    # Distribute any remainder
    category_counts = [trials_per_category] * 4
    remainder = n_pattern_trials % 4
    for i in range(remainder):
        category_counts[i] += 1

    time = np.linspace(0, 10, n_timepoints)
    all_trials = []

    # Category 1: Low Frequency Oscillations (1.5 Hz) with noise
    # Very distinct from Category 2
    base_freq_low = 1.5
    for i in range(category_counts[0]):
        frequency = base_freq_low + np.random.uniform(-0.1, 0.1)  # Very tight
        amplitude = 1.0 + np.random.uniform(-0.08, 0.08)
        phase = np.random.uniform(0, 2 * np.pi)
        signal = amplitude * np.sin(2 * np.pi * frequency * time / 10 + phase)
        noise = np.random.normal(0, 0.08, n_timepoints)
        all_trials.append(signal + noise)

    # Category 2: High Frequency Oscillations (6 Hz) with noise
    # Much higher frequency, clearly separable from Category 1
    base_freq_high = 6.0
    for i in range(category_counts[1]):
        frequency = base_freq_high + np.random.uniform(-0.2, 0.2)
        amplitude = 1.0 + np.random.uniform(-0.08, 0.08)
        phase = np.random.uniform(0, 2 * np.pi)
        signal = amplitude * np.sin(2 * np.pi * frequency * time / 10 + phase)
        noise = np.random.normal(0, 0.08, n_timepoints)
        all_trials.append(signal + noise)

    # Category 3: Damped Oscillations with noise
    # Characteristic exponential decay envelope
    for i in range(category_counts[2]):
        frequency = 3.5 + np.random.uniform(-0.2, 0.2)
        amplitude = 1.0 + np.random.uniform(-0.08, 0.08)
        decay_rate = 0.45 + np.random.uniform(-0.03, 0.03)  # Tight decay
        phase = np.random.uniform(0, 2 * np.pi)
        envelope = amplitude * np.exp(-decay_rate * time)
        signal = envelope * np.sin(2 * np.pi * frequency * time / 10 + phase)
        noise = np.random.normal(0, 0.06, n_timepoints)
        all_trials.append(signal + noise)

    # Category 4: Amplitude Modulated oscillations with noise
    # Distinctive slow "beating" pattern
    for i in range(category_counts[3]):
        carrier_freq = 5.5 + np.random.uniform(-0.3, 0.3)
        modulator_freq = 0.6 + np.random.uniform(-0.05, 0.05)  # Very slow envelope
        amplitude = 1.0 + np.random.uniform(-0.08, 0.08)
        modulation_depth = 0.75 + np.random.uniform(-0.08, 0.08)

        carrier = np.sin(2 * np.pi * carrier_freq * time / 10)
        modulator = 1 + modulation_depth * np.sin(2 * np.pi * modulator_freq * time / 10)
        signal = amplitude * carrier * modulator
        noise = np.random.normal(0, 0.08, n_timepoints)
        all_trials.append(signal + noise)

    # Add exactly 3 outliers
    # Outlier 1: Random walk
    steps = np.random.normal(0, 0.12, n_timepoints)
    signal = np.cumsum(steps)
    signal = signal / (np.std(signal) + 1e-8) * 0.6
    all_trials.append(signal)

    # Outlier 2: Flat line with minimal noise
    level = np.random.uniform(-0.3, 0.3)
    signal = np.ones(n_timepoints) * level + np.random.normal(0, 0.02, n_timepoints)
    all_trials.append(signal)

    # Outlier 3: High frequency noise
    signal = np.random.normal(0, 0.4, n_timepoints)
    all_trials.append(signal)

    # Stack and shuffle to mix categories
    data = np.array(all_trials, dtype=np.float64)
    shuffle_idx = np.random.permutation(n_trials)
    data = data[shuffle_idx]

    return data


def save_example_data(filepath: str = "example_data.npz", seed: int = 42) -> None:
    """
    Generate and save example dataset to .npz file.

    Parameters
    ----------
    filepath : str, default="example_data.npz"
        Path where the .npz file will be saved
    seed : int, default=42
        Random seed for reproducibility
    """
    data = generate_synthetic_data(n_trials=50, n_timepoints=101, seed=seed)
    np.savez(filepath, trials=data)
    print(f"Example data saved to {filepath}")
    print(f"Shape: {data.shape}")
    print(f"Data range: [{data.min():.3f}, {data.max():.3f}]")


if __name__ == "__main__":
    # Generate example data when run directly
    save_example_data()
