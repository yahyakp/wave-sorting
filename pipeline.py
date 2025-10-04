"""
Core analysis pipeline for time-series clustering.

Implements PCA dimensionality reduction, DBSCAN clustering,
and interactive visualization functions.
"""

import numpy as np
import logging
from typing import Tuple, Optional, List
from sklearn.decomposition import PCA, KernelPCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, MiniBatchKMeans, SpectralClustering
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import umap
import pywt
import hdbscan
import seaborn as sns
import matplotlib.pyplot as plt
from io import BytesIO
import base64

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def apply_cwt(
    data: np.ndarray,
    wavelet: str = 'morl',
    scales: np.ndarray = None
) -> np.ndarray:
    """
    Apply Continuous Wavelet Transform to time-series data.

    Parameters
    ----------
    data : np.ndarray
        Input data, shape (n_trials, n_timepoints)
    wavelet : str, default='morl'
        Wavelet to use (morl, mexh, gaus1, etc.)
    scales : np.ndarray, optional
        Scales for CWT. If None, uses np.arange(1, 129)

    Returns
    -------
    cwt_features : np.ndarray
        Flattened CWT coefficients, shape (n_trials, n_scales * n_timepoints)
    """
    if scales is None:
        scales = np.arange(1, 129)

    n_trials, n_timepoints = data.shape
    n_scales = len(scales)

    logger.info(f"Applying CWT with wavelet={wavelet}, scales=1-{scales[-1]}")

    cwt_features = []
    for trial in data:
        coefficients, _ = pywt.cwt(trial, scales, wavelet)
        # Flatten row-by-row (scales × timepoints → 1D vector)
        flattened = coefficients.flatten()
        cwt_features.append(flattened)

    cwt_features = np.array(cwt_features)
    logger.info(f"CWT complete: output shape={cwt_features.shape}")

    return cwt_features


def apply_dwt(
    data: np.ndarray,
    wavelet: str = 'db4',
    level: int = 3
) -> np.ndarray:
    """
    Apply Discrete Wavelet Transform to time-series data.

    Parameters
    ----------
    data : np.ndarray
        Input data, shape (n_trials, n_timepoints)
    wavelet : str, default='db4'
        Wavelet to use (haar, db1-db20, sym2-sym20)
    level : int, default=3
        Decomposition level

    Returns
    -------
    dwt_features : np.ndarray
        Concatenated wavelet coefficients from all levels, shape (n_trials, n_coefficients)
    """
    n_trials = data.shape[0]

    logger.info(f"Applying DWT with wavelet={wavelet}, level={level}")

    dwt_features = []
    for trial in data:
        coeffs = pywt.wavedec(trial, wavelet, level=level)
        # Concatenate all coefficients (approximation + all details)
        concatenated = np.concatenate(coeffs)
        dwt_features.append(concatenated)

    dwt_features = np.array(dwt_features)
    logger.info(f"DWT complete: output shape={dwt_features.shape}")

    return dwt_features


def run_pca(
    data: np.ndarray,
    variance_threshold: float = 0.90,
    max_pcs: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Apply PCA dimensionality reduction to time-series data.

    Parameters
    ----------
    data : np.ndarray
        Input data of shape (n_trials, n_timepoints)
    variance_threshold : float, default=0.90
        Cumulative variance threshold (0-1) for selecting number of PCs
    max_pcs : int, optional
        Maximum number of PCs to retain (hard cap)

    Returns
    -------
    pc_data : np.ndarray
        Transformed data in PC space, shape (n_trials, n_pcs_selected)
    explained_variance : np.ndarray
        Explained variance ratio for each PC
    n_pcs_selected : int
        Number of PCs selected based on threshold and max_pcs

    Notes
    -----
    Data is standardized (mean=0, std=1 per timepoint) before PCA.
    """
    logger.info(f"Running PCA on data with shape {data.shape}")

    # Standardize data (per timepoint)
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    # Fit PCA with all components
    pca = PCA()
    pca.fit(data_scaled)
    explained_variance = pca.explained_variance_ratio_

    # Determine number of PCs to select
    cumsum_variance = np.cumsum(explained_variance)
    n_pcs_by_threshold = np.argmax(cumsum_variance >= variance_threshold) + 1

    # Apply max_pcs cap if specified
    if max_pcs is not None:
        n_pcs_selected = min(n_pcs_by_threshold, max_pcs)
    else:
        n_pcs_selected = n_pcs_by_threshold

    # Handle edge case: not enough PCs available
    n_pcs_available = len(explained_variance)
    if n_pcs_selected > n_pcs_available:
        logger.warning(
            f"Requested {n_pcs_selected} PCs, but only {n_pcs_available} available. "
            f"Using all available PCs."
        )
        n_pcs_selected = n_pcs_available

    # Transform data using selected PCs
    pca_selected = PCA(n_components=n_pcs_selected)
    pc_data = pca_selected.fit_transform(data_scaled)

    total_variance_captured = cumsum_variance[n_pcs_selected - 1]
    logger.info(
        f"Selected {n_pcs_selected} PCs capturing "
        f"{total_variance_captured * 100:.2f}% variance"
    )

    return pc_data, explained_variance, n_pcs_selected


def run_kernel_pca(
    data: np.ndarray,
    n_components: int = 10,
    kernel: str = 'rbf',
    gamma: Optional[float] = None,
    degree: int = 3,
    coef0: float = 1.0
) -> Tuple[np.ndarray, int]:
    """
    Apply Kernel PCA dimensionality reduction.

    Parameters
    ----------
    data : np.ndarray
        Input data, shape (n_trials, n_features)
    n_components : int, default=10
        Number of components to extract
    kernel : str, default='rbf'
        Kernel type: 'rbf' or 'poly'
    gamma : float, optional
        Kernel coefficient for rbf and poly. If None, defaults to 1/n_features
    degree : int, default=3
        Degree for polynomial kernel
    coef0 : float, default=1.0
        Independent term in polynomial kernel

    Returns
    -------
    kpc_data : np.ndarray
        Transformed data in kernel PC space
    n_components : int
        Number of components extracted
    """
    logger.info(f"Running Kernel PCA with kernel={kernel}, n_components={n_components}")

    # Standardize data
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    # Set gamma default
    if gamma is None:
        gamma = 1.0 / data.shape[1]

    # Create Kernel PCA
    if kernel == 'rbf':
        kpca = KernelPCA(
            n_components=n_components,
            kernel='rbf',
            gamma=gamma,
            fit_inverse_transform=False
        )
    elif kernel == 'poly':
        kpca = KernelPCA(
            n_components=n_components,
            kernel='poly',
            degree=degree,
            gamma=gamma,
            coef0=coef0,
            fit_inverse_transform=False
        )
    else:
        raise ValueError(f"Unsupported kernel: {kernel}")

    kpc_data = kpca.fit_transform(data_scaled)

    logger.info(f"Kernel PCA complete: {n_components} components extracted")

    return kpc_data, n_components


def run_umap(
    pc_data: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    metric: str = 'euclidean'
) -> np.ndarray:
    """
    Apply UMAP dimensionality reduction to PC data.

    Parameters
    ----------
    pc_data : np.ndarray
        Input PC data, shape (n_trials, n_pcs)
    n_neighbors : int, default=15
        Number of neighbors for UMAP
    min_dist : float, default=0.1
        Minimum distance between points in UMAP embedding
    metric : str, default='euclidean'
        Distance metric for UMAP

    Returns
    -------
    umap_embedding : np.ndarray
        2D UMAP embedding, shape (n_trials, 2)
    """
    logger.info(f"Running UMAP with n_neighbors={n_neighbors}, min_dist={min_dist}, metric={metric}")

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=42
    )

    umap_embedding = reducer.fit_transform(pc_data)
    logger.info(f"UMAP complete: embedding shape={umap_embedding.shape}")

    return umap_embedding


def run_dbscan(
    pc_data: np.ndarray,
    eps: float = 0.5,
    min_samples: int = 3
) -> np.ndarray:
    """
    Apply DBSCAN clustering to PC-transformed data.

    Parameters
    ----------
    pc_data : np.ndarray
        Data in PC space, shape (n_trials, n_pcs)
    eps : float, default=0.5
        Maximum distance between two samples for them to be in same neighborhood
    min_samples : int, default=3
        Minimum number of samples in a neighborhood for a point to be core point

    Returns
    -------
    labels : np.ndarray
        Cluster labels for each trial. Noise points have label -1.

    Notes
    -----
    Uses Euclidean distance metric.
    """
    logger.info(f"Running DBSCAN with eps={eps}, min_samples={min_samples}")

    clustering = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean')
    labels = clustering.fit_predict(pc_data)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)

    logger.info(f"DBSCAN found {n_clusters} clusters and {n_noise} noise points")

    # Warnings for edge cases
    if n_clusters == 0:
        logger.warning("DBSCAN found 0 clusters. All points classified as noise.")
    elif n_clusters == 1:
        logger.warning("DBSCAN found only 1 cluster. Consider adjusting parameters.")

    return labels


def run_minibatch_kmeans(
    pc_data: np.ndarray,
    n_clusters: int = 3,
    batch_size: int = 100,
    max_iter: int = 100
) -> np.ndarray:
    """
    Apply MiniBatch K-Means clustering to PC-transformed data.

    Parameters
    ----------
    pc_data : np.ndarray
        Data in PC space, shape (n_trials, n_pcs)
    n_clusters : int, default=3
        Number of clusters
    batch_size : int, default=100
        Size of mini batches
    max_iter : int, default=100
        Maximum number of iterations

    Returns
    -------
    labels : np.ndarray
        Cluster labels for each trial
    """
    logger.info(f"Running MiniBatch K-Means with n_clusters={n_clusters}, batch_size={batch_size}")

    clustering = MiniBatchKMeans(n_clusters=n_clusters, batch_size=batch_size, max_iter=max_iter, random_state=42)
    labels = clustering.fit_predict(pc_data)

    logger.info(f"MiniBatch K-Means found {n_clusters} clusters")

    return labels


def run_spectral_clustering(
    pc_data: np.ndarray,
    n_clusters: int = 3,
    affinity: str = 'rbf',
    gamma: float = 1.0
) -> np.ndarray:
    """
    Apply Spectral Clustering to PC-transformed data.

    Parameters
    ----------
    pc_data : np.ndarray
        Data in PC space, shape (n_trials, n_pcs)
    n_clusters : int, default=3
        Number of clusters
    affinity : str, default='rbf'
        Affinity kernel ('rbf', 'nearest_neighbors')
    gamma : float, default=1.0
        Kernel coefficient for rbf

    Returns
    -------
    labels : np.ndarray
        Cluster labels for each trial
    """
    logger.info(f"Running Spectral Clustering with n_clusters={n_clusters}, affinity={affinity}")

    clustering = SpectralClustering(n_clusters=n_clusters, affinity=affinity, gamma=gamma, random_state=42)
    labels = clustering.fit_predict(pc_data)

    logger.info(f"Spectral Clustering found {n_clusters} clusters")

    return labels


def run_hdbscan(
    pc_data: np.ndarray,
    min_cluster_size: int = 5,
    min_samples: int = 3
) -> np.ndarray:
    """
    Apply HDBSCAN clustering to PC-transformed data.

    Parameters
    ----------
    pc_data : np.ndarray
        Data in PC space, shape (n_trials, n_pcs)
    min_cluster_size : int, default=5
        Minimum size of clusters
    min_samples : int, default=3
        Number of samples in neighborhood for core points

    Returns
    -------
    labels : np.ndarray
        Cluster labels for each trial. Noise points have label -1.
    """
    logger.info(f"Running HDBSCAN with min_cluster_size={min_cluster_size}, min_samples={min_samples}")

    clustering = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples)
    labels = clustering.fit_predict(pc_data)

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)

    logger.info(f"HDBSCAN found {n_clusters} clusters and {n_noise} noise points")

    return labels


def create_pc_scatter_plot(
    pc_data: np.ndarray,
    labels: np.ndarray,
    x_label: str = "PC1",
    y_label: str = "PC2",
    title: str = "Clustering Result"
) -> go.Figure:
    """
    Create interactive scatter plot colored by cluster.

    Parameters
    ----------
    pc_data : np.ndarray
        Data in 2D space, shape (n_trials, 2)
    labels : np.ndarray
        Cluster labels for each trial
    x_label : str
        Label for x-axis (default: "PC1")
    y_label : str
        Label for y-axis (default: "PC2")
    title : str
        Plot title (default: "Clustering Result")

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Interactive Plotly figure
    """
    # Prepare data
    trial_indices = np.arange(len(labels))
    cluster_labels_str = [f"Cluster {l}" if l != -1 else "Noise" for l in labels]

    # Create color mapping
    unique_labels = sorted(set(labels))
    color_palette = px.colors.qualitative.Set2

    color_map = {}
    cluster_idx = 0
    for label in unique_labels:
        if label == -1:
            color_map[label] = 'rgba(128, 128, 128, 0.6)'  # Gray for noise
        else:
            color_map[label] = color_palette[cluster_idx % len(color_palette)]
            cluster_idx += 1

    colors = [color_map[l] for l in labels]

    # Create scatter plot
    fig = go.Figure()

    # Add traces per cluster for proper legend
    for label in unique_labels:
        mask = labels == label
        label_name = f"Cluster {label}" if label != -1 else "Noise"

        fig.add_trace(go.Scatter(
            x=pc_data[mask, 0],
            y=pc_data[mask, 1],
            mode='markers',
            name=label_name,
            marker=dict(
                size=8,
                color=color_map[label],
                line=dict(width=1, color='white')
            ),
            customdata=trial_indices[mask],
            hovertemplate=f'<b>Trial %{{customdata}}</b><br>' +
                          f'{x_label}: %{{x:.3f}}<br>' +
                          f'{y_label}: %{{y:.3f}}<br>' +
                          f'{label_name}<extra></extra>'
        ))

    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title=y_label,
        hovermode='closest',
        template='plotly_white',
        width=800,
        height=600
    )

    return fig


def create_timeseries_overlay(
    original_data: np.ndarray,
    labels: np.ndarray
) -> go.Figure:
    """
    Create spaghetti plot of all time series colored by cluster.

    Parameters
    ----------
    original_data : np.ndarray
        Original time-series data, shape (n_trials, n_timepoints)
    labels : np.ndarray
        Cluster labels for each trial

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Interactive Plotly figure
    """
    n_trials, n_timepoints = original_data.shape
    time = np.arange(n_timepoints)

    # Create color mapping (same as scatter plot)
    unique_labels = sorted(set(labels))
    color_palette = px.colors.qualitative.Set2

    color_map = {}
    cluster_idx = 0
    for label in unique_labels:
        if label == -1:
            color_map[label] = 'rgba(128, 128, 128, 0.5)'  # Gray for noise
        else:
            # Get color and convert to rgba with transparency
            color = color_palette[cluster_idx % len(color_palette)]
            # Handle both hex and rgb formats
            if color.startswith('#'):
                rgb = px.colors.hex_to_rgb(color)
                color_map[label] = f'rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.6)'
            else:
                # Already rgb format, just add alpha
                color_map[label] = color.replace('rgb(', 'rgba(').replace(')', ', 0.6)')
            cluster_idx += 1

    fig = go.Figure()

    # Add traces per cluster (group for cleaner legend)
    for label in unique_labels:
        mask = labels == label
        label_name = f"Cluster {label}" if label != -1 else "Noise"
        trial_indices = np.where(mask)[0]

        # Add all trials in this cluster as a single trace with showlegend=True only for first
        for idx, trial_idx in enumerate(trial_indices):
            fig.add_trace(go.Scatter(
                x=time,
                y=original_data[trial_idx],
                mode='lines',
                name=label_name,
                line=dict(color=color_map[label], width=1),
                legendgroup=label_name,
                showlegend=(idx == 0),  # Only show legend for first trial in cluster
                customdata=[trial_idx] * n_timepoints,
                hovertemplate=f'<b>Trial {trial_idx}</b><br>' +
                              'Time: %{x}<br>' +
                              'Amplitude: %{y:.3f}<br>' +
                              f'{label_name}<extra></extra>'
            ))

    fig.update_layout(
        title="Time Series Colored by Cluster Assignment",
        xaxis_title="Time (arbitrary units)",
        yaxis_title="Amplitude",
        hovermode='closest',
        template='plotly_white',
        width=800,
        height=600
    )

    return fig


def create_scree_plot(
    explained_variance: np.ndarray,
    n_pcs_selected: int,
    threshold: float
) -> go.Figure:
    """
    Create scree plot showing explained variance per PC.

    Parameters
    ----------
    explained_variance : np.ndarray
        Explained variance ratio for each PC
    n_pcs_selected : int
        Number of PCs selected (for vertical line)
    threshold : float
        Variance threshold used (for horizontal line on cumulative plot)

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Interactive Plotly figure with dual y-axes
    """
    n_components = len(explained_variance)
    pc_numbers = np.arange(1, n_components + 1)
    cumulative_variance = np.cumsum(explained_variance)

    # Create figure with secondary y-axis
    fig = go.Figure()

    # Bar chart for individual variance
    fig.add_trace(go.Bar(
        x=pc_numbers,
        y=explained_variance * 100,
        name='Individual Variance',
        marker_color='rgba(55, 128, 191, 0.7)',
        yaxis='y',
        hovertemplate='PC%{x}<br>Variance: %{y:.2f}%<extra></extra>'
    ))

    # Line plot for cumulative variance
    fig.add_trace(go.Scatter(
        x=pc_numbers,
        y=cumulative_variance * 100,
        name='Cumulative Variance',
        mode='lines+markers',
        line=dict(color='rgba(219, 64, 82, 1)', width=3),
        marker=dict(size=6),
        yaxis='y2',
        hovertemplate='PC%{x}<br>Cumulative: %{y:.2f}%<extra></extra>'
    ))

    # Add threshold line
    fig.add_hline(
        y=threshold * 100,
        line_dash="dash",
        line_color="green",
        annotation_text=f"Threshold: {threshold * 100:.0f}%",
        annotation_position="right",
        yref='y2'
    )

    # Add vertical line for selected PCs
    fig.add_vline(
        x=n_pcs_selected,
        line_dash="dash",
        line_color="purple",
        annotation_text=f"Selected: {n_pcs_selected} PCs",
        annotation_position="top"
    )

    # Update layout with dual y-axes
    fig.update_layout(
        title="PCA Scree Plot (Explained Variance)",
        xaxis_title="Principal Component",
        yaxis=dict(
            title="Individual Variance Explained (%)",
            side='left',
            range=[0, max(explained_variance * 100) * 1.1]
        ),
        yaxis2=dict(
            title="Cumulative Variance Explained (%)",
            side='right',
            overlaying='y',
            range=[0, 105]
        ),
        template='plotly_white',
        width=800,
        height=500,
        hovermode='x unified'
    )

    return fig


def create_pairplot(
    pc_data: np.ndarray,
    labels: np.ndarray,
    max_pcs: int = 5,
    pc_prefix: str = "PC"
) -> go.Figure:
    """
    Create pairplot of PCs with KDE on diagonal and scatter plots on off-diagonal.

    Parameters
    ----------
    pc_data : np.ndarray
        PC data, shape (n_trials, n_pcs)
    labels : np.ndarray
        Cluster labels for each trial
    max_pcs : int, default=5
        Maximum number of PCs to include in pairplot
    pc_prefix : str, default="PC"
        Prefix for component labels (e.g., "PC" or "kPC")

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Interactive Plotly figure with pairplot
    """
    n_pcs_available = pc_data.shape[1]
    n_pcs_to_plot = min(max_pcs, n_pcs_available)

    logger.info(f"Creating pairplot with {n_pcs_to_plot} PCs")

    # Create color mapping
    unique_labels = sorted(set(labels))
    color_palette = px.colors.qualitative.Set2

    color_map = {}
    cluster_idx = 0
    for label in unique_labels:
        if label == -1:
            color_map[label] = 'rgba(128, 128, 128, 0.6)'
        else:
            color_map[label] = color_palette[cluster_idx % len(color_palette)]
            cluster_idx += 1

    # Create subplot grid
    fig = make_subplots(
        rows=n_pcs_to_plot,
        cols=n_pcs_to_plot,
        shared_xaxes=False,
        shared_yaxes=False,
        horizontal_spacing=0.02,
        vertical_spacing=0.02
    )

    # Prepare data
    df = pd.DataFrame(
        pc_data[:, :n_pcs_to_plot],
        columns=[f'{pc_prefix}{i+1}' for i in range(n_pcs_to_plot)]
    )
    df['cluster'] = labels

    # Fill the grid
    for row in range(n_pcs_to_plot):
        for col in range(n_pcs_to_plot):
            if col > row:  # Upper triangle - leave empty (corner=True)
                continue

            pc_y = f'{pc_prefix}{row+1}'
            pc_x = f'{pc_prefix}{col+1}'

            if row == col:  # Diagonal - KDE plots using seaborn
                for label in unique_labels:
                    mask = labels == label
                    data_subset = pc_data[mask, row]

                    if len(data_subset) < 2:
                        continue

                    label_name = f"Cluster {label}" if label != -1 else "Noise"

                    # Create KDE using seaborn
                    try:
                        # Use seaborn to compute KDE
                        x_range = np.linspace(data_subset.min(), data_subset.max(), 200)
                        kde_values = sns.kdeplot(x=data_subset, cut=0, gridsize=200).get_lines()[0].get_data()
                        plt.close()  # Close the matplotlib figure

                        fig.add_trace(
                            go.Scatter(
                                x=kde_values[0],
                                y=kde_values[1],
                                mode='lines',
                                name=label_name,
                                line=dict(color=color_map[label], width=2),
                                fill='tozeroy',
                                fillcolor=color_map[label].replace(')', ', 0.3)').replace('rgb', 'rgba') if 'rgb' in color_map[label] else color_map[label],
                                showlegend=(row == 0 and col == 0),
                                legendgroup=label_name
                            ),
                            row=row+1,
                            col=col+1
                        )
                    except:
                        # Fallback to histogram if KDE fails
                        fig.add_trace(
                            go.Histogram(
                                x=data_subset,
                                name=label_name,
                                marker_color=color_map[label],
                                opacity=0.6,
                                nbinsx=20,
                                histnorm='probability density',
                                showlegend=(row == 0 and col == 0),
                                legendgroup=label_name
                            ),
                            row=row+1,
                            col=col+1
                        )
            else:  # Off-diagonal - scatter plots
                for label in unique_labels:
                    mask = labels == label
                    label_name = f"Cluster {label}" if label != -1 else "Noise"

                    fig.add_trace(
                        go.Scatter(
                            x=pc_data[mask, col],
                            y=pc_data[mask, row],
                            mode='markers',
                            name=label_name,
                            marker=dict(
                                size=4,
                                color=color_map[label],
                                opacity=0.6
                            ),
                            showlegend=False,
                            legendgroup=label_name
                        ),
                        row=row+1,
                        col=col+1
                    )

            # Update axes labels (only on edges)
            if col == 0:
                fig.update_yaxes(title_text=f'{pc_prefix}{row+1}', row=row+1, col=col+1)
            if row == n_pcs_to_plot - 1:
                fig.update_xaxes(title_text=f'{pc_prefix}{col+1}', row=row+1, col=col+1)

    # Update overall layout
    fig.update_layout(
        title="PC Pairplot with KDE (Diagonal) and Scatter (Lower Triangle)",
        template='plotly_white',
        width=200 * n_pcs_to_plot,
        height=200 * n_pcs_to_plot,
        showlegend=True
    )

    return fig


def create_cluster_specific_timeseries(
    original_data: np.ndarray,
    labels: np.ndarray,
    selected_clusters: List[int]
) -> go.Figure:
    """
    Create spaghetti plot for specific selected clusters only.

    Parameters
    ----------
    original_data : np.ndarray
        Original time-series data, shape (n_trials, n_timepoints)
    labels : np.ndarray
        Cluster labels for each trial
    selected_clusters : List[int]
        List of cluster labels to display

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Interactive Plotly figure with selected clusters
    """
    n_trials, n_timepoints = original_data.shape
    time = np.arange(n_timepoints)

    # Create color mapping
    unique_labels = sorted(set(labels))
    color_palette = px.colors.qualitative.Set2

    color_map = {}
    cluster_idx = 0
    for label in unique_labels:
        if label == -1:
            color_map[label] = 'rgba(128, 128, 128, 0.5)'
        else:
            color = color_palette[cluster_idx % len(color_palette)]
            if color.startswith('#'):
                rgb = px.colors.hex_to_rgb(color)
                color_map[label] = f'rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.6)'
            else:
                color_map[label] = color.replace('rgb(', 'rgba(').replace(')', ', 0.6)')
            cluster_idx += 1

    fig = go.Figure()

    # Filter and plot only selected clusters
    for label in selected_clusters:
        if label not in labels:
            continue

        mask = labels == label
        label_name = f"Cluster {label}" if label != -1 else "Noise"
        trial_indices = np.where(mask)[0]

        for idx, trial_idx in enumerate(trial_indices):
            fig.add_trace(go.Scatter(
                x=time,
                y=original_data[trial_idx],
                mode='lines',
                name=label_name,
                line=dict(color=color_map[label], width=1.5),
                legendgroup=label_name,
                showlegend=(idx == 0),
                customdata=[trial_idx] * n_timepoints,
                hovertemplate=f'<b>Trial {trial_idx}</b><br>' +
                              'Time: %{x}<br>' +
                              'Amplitude: %{y:.3f}<br>' +
                              f'{label_name}<extra></extra>'
            ))

    fig.update_layout(
        title=f"Time Series for Selected Clusters: {selected_clusters}",
        xaxis_title="Time (arbitrary units)",
        yaxis_title="Amplitude",
        hovermode='closest',
        template='plotly_white',
        width=800,
        height=600
    )

    return fig
