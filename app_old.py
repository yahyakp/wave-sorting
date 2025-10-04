"""
Interactive time-series clustering application using Gradio.

Provides a web-based UI for:
- Data loading (example, generate, or upload)
- PCA dimensionality reduction with tunable parameters
- DBSCAN clustering with tunable hyperparameters
- Interactive visualization of results
"""

import gradio as gr
import numpy as np
import logging
from typing import Optional, Tuple, Dict, Any
from pathlib import Path

from data_generation import generate_synthetic_data
from pipeline import (
    apply_cwt,
    apply_dwt,
    run_pca,
    run_kernel_pca,
    run_umap,
    run_dbscan,
    create_pc_scatter_plot,
    create_timeseries_overlay,
    create_scree_plot,
    create_pairplot,
    create_cluster_specific_timeseries
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Global state for loaded data
current_data: Optional[np.ndarray] = None


def validate_data(data: np.ndarray) -> Tuple[bool, str]:
    """
    Validate input data for pipeline requirements.

    Parameters
    ----------
    data : np.ndarray
        Input data to validate

    Returns
    -------
    is_valid : bool
        True if data passes all validation checks
    message : str
        Error message if invalid, empty string if valid
    """
    # Check for NaN or Inf
    if np.isnan(data).any() or np.isinf(data).any():
        return False, "❌ Data contains NaN or Inf values. Please clean your data before uploading."

    # Check shape
    if data.ndim != 2:
        return False, f"❌ Invalid data shape {data.shape}. Expected 2D array (n_trials, n_timepoints)."

    n_trials, n_timepoints = data.shape

    # Check minimum requirements
    if n_trials < 5:
        return False, f"❌ Insufficient data. Need at least 5 trials. Got {n_trials} trials."

    if n_timepoints < 10:
        return False, f"❌ Insufficient data. Need at least 10 timepoints. Got {n_timepoints} timepoints."

    return True, ""


def load_example_data() -> Tuple[str, str]:
    """
    Load pre-generated example data.

    Returns
    -------
    status_message : str
        Status message for display
    info_message : str
        Additional info about loaded data
    """
    global current_data

    example_path = Path("example_data.npz")
    if not example_path.exists():
        return "❌ Example data file not found. Please generate it first.", ""

    try:
        loaded = np.load(example_path)
        if 'trials' not in loaded:
            return f"❌ Invalid .npz file. Expected key 'trials' not found. Available keys: {list(loaded.keys())}", ""

        data = loaded['trials']
        is_valid, error_msg = validate_data(data)

        if not is_valid:
            return error_msg, ""

        current_data = data
        logger.info(f"Loaded example data: shape={data.shape}")

        return (
            "✅ Example data loaded successfully!",
            f"📊 Data shape: {data.shape[0]} trials × {data.shape[1]} timepoints"
        )

    except Exception as e:
        logger.error(f"Error loading example data: {e}")
        return f"❌ Error loading example data: {str(e)}", ""


def generate_new_data() -> Tuple[str, str]:
    """
    Generate new synthetic data.

    Returns
    -------
    status_message : str
        Status message for display
    info_message : str
        Additional info about generated data
    """
    global current_data

    try:
        data = generate_synthetic_data(n_trials=50, n_timepoints=101, seed=None)
        is_valid, error_msg = validate_data(data)

        if not is_valid:
            return error_msg, ""

        current_data = data
        logger.info(f"Generated new synthetic data: shape={data.shape}")

        return (
            "✅ New synthetic data generated successfully!",
            f"📊 Data shape: {data.shape[0]} trials × {data.shape[1]} timepoints"
        )

    except Exception as e:
        logger.error(f"Error generating data: {e}")
        return f"❌ Error generating data: {str(e)}", ""


def upload_custom_data(file) -> Tuple[str, str]:
    """
    Load custom data from uploaded .npz file.

    Parameters
    ----------
    file : gr.File
        Uploaded file object

    Returns
    -------
    status_message : str
        Status message for display
    info_message : str
        Additional info about loaded data
    """
    global current_data

    if file is None:
        return "❌ No file uploaded.", ""

    try:
        loaded = np.load(file.name)

        if 'trials' not in loaded:
            return f"❌ Invalid .npz file. Expected key 'trials' not found. Available keys: {list(loaded.keys())}", ""

        data = loaded['trials']
        is_valid, error_msg = validate_data(data)

        if not is_valid:
            return error_msg, ""

        current_data = data
        logger.info(f"Loaded custom data: shape={data.shape}")

        return (
            "✅ Custom data loaded successfully!",
            f"📊 Data shape: {data.shape[0]} trials × {data.shape[1]} timepoints"
        )

    except Exception as e:
        logger.error(f"Error loading custom data: {e}")
        return f"❌ Error loading custom data: {str(e)}", ""


def run_clustering_pipeline(
    variance_threshold: float,
    max_pcs: int,
    use_umap: bool,
    n_neighbors: int,
    min_dist: float,
    umap_metric: str,
    eps: float,
    min_samples: int,
    pairplot_max_pcs: int
) -> Tuple[Any, Any, Any, str, str, str]:
    """
    Execute full clustering pipeline: PCA → DBSCAN → Visualization.

    Parameters
    ----------
    variance_threshold : float
        PCA variance threshold (as percentage, will be converted to 0-1)
    max_pcs : int
        Maximum number of PCs to retain
    eps : float
        DBSCAN epsilon parameter
    min_samples : int
        DBSCAN min_samples parameter

    Returns
    -------
    pc_scatter_fig : plotly.graph_objects.Figure
        PC space scatter plot
    timeseries_fig : plotly.graph_objects.Figure
        Time series overlay plot
    scree_fig : plotly.graph_objects.Figure
        Scree plot
    pca_info : str
        PCA summary information
    dbscan_info : str
        DBSCAN summary information
    status_log : str
        Pipeline execution log
    """
    global current_data

    if current_data is None:
        error_msg = "❌ No data loaded. Please load data first."
        return None, None, None, "", "", error_msg

    try:
        log_messages = []

        # Step 1: PCA
        log_messages.append("🔄 Running PCA...")
        variance_threshold_decimal = variance_threshold / 100.0
        max_pcs_arg = max_pcs if max_pcs > 0 else None

        pc_data, explained_variance, n_pcs_selected = run_pca(
            current_data,
            variance_threshold=variance_threshold_decimal,
            max_pcs=max_pcs_arg
        )

        cumsum_variance = np.cumsum(explained_variance)
        variance_captured = cumsum_variance[n_pcs_selected - 1] * 100

        pca_info = (
            f"✅ PCA Complete\n"
            f"Number of PCs selected: {n_pcs_selected}\n"
            f"Variance captured: {variance_captured:.2f}%"
        )
        log_messages.append(f"✅ PCA: {n_pcs_selected} PCs capturing {variance_captured:.2f}% variance")

        # Step 1.5: Determine PCs for clustering (min 10, or to capture 95% variance)
        n_pcs_for_clustering = max(10, np.argmax(cumsum_variance >= 0.95) + 1)
        n_pcs_for_clustering = min(n_pcs_for_clustering, n_pcs_selected)
        pc_data_for_clustering = pc_data[:, :n_pcs_for_clustering]
        log_messages.append(f"📊 Using {n_pcs_for_clustering} PCs for clustering (min 10, or 95% variance)")

        # Step 2: Optional UMAP
        if use_umap:
            log_messages.append("🔄 Running UMAP...")
            umap_embedding = run_umap(pc_data_for_clustering, n_neighbors=n_neighbors, min_dist=min_dist, metric=umap_metric)
            log_messages.append(f"✅ UMAP complete: 2D embedding created")
            clustering_data = umap_embedding
        else:
            clustering_data = pc_data_for_clustering

        # Step 3: DBSCAN
        log_messages.append("🔄 Running DBSCAN...")
        labels = run_dbscan(clustering_data, eps=eps, min_samples=min_samples)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)

        dbscan_info = (
            f"✅ DBSCAN Complete\n"
            f"Number of clusters: {n_clusters}\n"
            f"Noise points: {n_noise}"
        )
        log_messages.append(f"✅ DBSCAN: {n_clusters} clusters, {n_noise} noise points")

        # Add warnings for edge cases
        if n_clusters == 0:
            warning = "⚠️ Warning: All points classified as noise. Try decreasing eps or min_samples."
            log_messages.append(warning)
        elif n_clusters == 1:
            warning = "⚠️ Warning: Only 1 cluster found. Consider adjusting eps or min_samples."
            log_messages.append(warning)

        # Step 4: Visualization
        log_messages.append("🔄 Generating visualizations...")

        # Choose visualization based on UMAP usage
        if use_umap:
            # If UMAP, show UMAP scatter plot
            pc_scatter_fig = create_pc_scatter_plot(umap_embedding, labels)
            log_messages.append("✅ UMAP scatter plot created")
        else:
            # If no UMAP, show pairplot of selected PCs
            pc_scatter_fig = create_pairplot(pc_data, labels, max_pcs=pairplot_max_pcs)
            log_messages.append(f"✅ Pairplot created with {pairplot_max_pcs} PCs")

        timeseries_fig = create_timeseries_overlay(current_data, labels)
        scree_fig = create_scree_plot(explained_variance, n_pcs_selected, variance_threshold_decimal)

        log_messages.append("✅ Visualizations complete")
        log_messages.append("🎉 Pipeline execution successful!")

        status_log = "\n".join(log_messages)

        return pc_scatter_fig, timeseries_fig, scree_fig, pca_info, dbscan_info, status_log

    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        error_msg = f"❌ Pipeline error: {str(e)}"
        return None, None, None, "", "", error_msg


# Build Gradio Interface
with gr.Blocks(title="Time-Series Clustering", theme=gr.themes.Soft()) as demo:

    gr.Markdown(
        """
        # 🌊 Time-Series Clustering Application

        Interactive clustering of time-series measurements using PCA + DBSCAN.
        Adjust parameters in real-time to explore different clustering solutions.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("## 📂 Data Source")

            data_source = gr.Radio(
                choices=["Use Pre-Generated Example Data", "Generate New Synthetic Data", "Upload Custom Data (.npz)"],
                value="Use Pre-Generated Example Data",
                label="Select Data Source",
                interactive=True
            )

            upload_file = gr.File(
                label="Upload .npz file (must contain 'trials' key)",
                file_types=[".npz"],
                visible=False
            )

            load_button = gr.Button("📥 Load Data", variant="primary")
            data_status = gr.Textbox(label="Status", interactive=False, lines=2)
            data_info = gr.Textbox(label="Data Info", interactive=False, lines=2)

            gr.Markdown("---")
            gr.Markdown("## ⚙️ PCA Parameters")

            variance_slider = gr.Slider(
                minimum=50,
                maximum=99,
                value=90,
                step=1,
                label="Variance Threshold (%)",
                info="Cumulative variance explained threshold"
            )

            max_pcs_slider = gr.Slider(
                minimum=0,
                maximum=20,
                value=0,
                step=1,
                label="Max PCs to Retain (0 = no limit)",
                info="Hard cap on number of principal components"
            )

            gr.Markdown("---")
            gr.Markdown("## 🗺️ UMAP (Optional)")

            use_umap_checkbox = gr.Checkbox(
                label="Use UMAP for dimensionality reduction",
                value=False,
                info="Apply UMAP before clustering (uses min 10 PCs or 95% variance)"
            )

            umap_n_neighbors_slider = gr.Slider(
                minimum=5,
                maximum=50,
                value=15,
                step=1,
                label="UMAP n_neighbors",
                info="Number of neighbors for UMAP",
                visible=False
            )

            umap_min_dist_slider = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                value=0.1,
                step=0.05,
                label="UMAP min_dist",
                info="Minimum distance between points",
                visible=False
            )

            umap_metric_dropdown = gr.Dropdown(
                choices=["euclidean", "manhattan", "cosine", "correlation"],
                value="euclidean",
                label="UMAP metric",
                info="Distance metric for UMAP",
                visible=False
            )

            gr.Markdown("---")
            gr.Markdown("## 📊 Pairplot Options (when UMAP not used)")

            pairplot_max_pcs_slider = gr.Slider(
                minimum=2,
                maximum=10,
                value=5,
                step=1,
                label="Max PCs in Pairplot",
                info="Number of PCs to show in pairplot grid"
            )

            gr.Markdown("---")
            gr.Markdown("## 🎯 DBSCAN Parameters")

            eps_slider = gr.Slider(
                minimum=0.1,
                maximum=8.0,
                value=0.5,
                step=0.1,
                label="eps (Epsilon)",
                info="Maximum distance for neighborhood"
            )

            min_samples_slider = gr.Slider(
                minimum=2,
                maximum=10,
                value=3,
                step=1,
                label="min_samples",
                info="Minimum samples per cluster"
            )

            run_button = gr.Button("🚀 Run Clustering", variant="primary", size="lg")

            pca_info_box = gr.Textbox(label="PCA Summary", interactive=False, lines=3)
            dbscan_info_box = gr.Textbox(label="DBSCAN Summary", interactive=False, lines=3)

        with gr.Column(scale=2):
            gr.Markdown("## 📊 Visualization Results")

            with gr.Tabs():
                with gr.Tab("UMAP/Pairplot"):
                    pc_scatter_plot = gr.Plot(label="UMAP Embedding or PC Pairplot")

                with gr.Tab("Time Series"):
                    timeseries_plot = gr.Plot(label="Time Series by Cluster")

                with gr.Tab("Scree Plot"):
                    scree_plot = gr.Plot(label="Explained Variance")

            status_log_box = gr.Textbox(
                label="Pipeline Log",
                interactive=False,
                lines=8,
                max_lines=15
            )

    # Event handlers
    def update_upload_visibility(choice):
        return gr.update(visible=(choice == "Upload Custom Data (.npz)"))

    def update_umap_visibility(use_umap):
        """Show/hide UMAP parameters based on checkbox"""
        return [gr.update(visible=use_umap)] * 3  # 3 UMAP controls

    data_source.change(
        fn=update_upload_visibility,
        inputs=[data_source],
        outputs=[upload_file]
    )

    use_umap_checkbox.change(
        fn=update_umap_visibility,
        inputs=[use_umap_checkbox],
        outputs=[umap_n_neighbors_slider, umap_min_dist_slider, umap_metric_dropdown]
    )

    def handle_load_data(choice, file):
        if choice == "Use Pre-Generated Example Data":
            return load_example_data()
        elif choice == "Generate New Synthetic Data":
            return generate_new_data()
        else:  # Upload Custom Data
            return upload_custom_data(file)

    load_button.click(
        fn=handle_load_data,
        inputs=[data_source, upload_file],
        outputs=[data_status, data_info]
    )

    run_button.click(
        fn=run_clustering_pipeline,
        inputs=[
            variance_slider,
            max_pcs_slider,
            use_umap_checkbox,
            umap_n_neighbors_slider,
            umap_min_dist_slider,
            umap_metric_dropdown,
            eps_slider,
            min_samples_slider,
            pairplot_max_pcs_slider
        ],
        outputs=[
            pc_scatter_plot,
            timeseries_plot,
            scree_plot,
            pca_info_box,
            dbscan_info_box,
            status_log_box
        ]
    )


def main():
    """Main entry point for the application."""
    logger.info("Starting Time-Series Clustering Application")
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860, inbrowser=True)


if __name__ == "__main__":
    main()
