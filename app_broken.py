"""
Interactive time-series clustering application using Gradio.

Full-featured application with:
- Wavelet preprocessing (CWT/DWT)
- Linear PCA or Kernel PCA
- Optional UMAP
- DBSCAN clustering
- Multiple visualization options
"""

import gradio as gr
import numpy as np
import logging
from typing import Optional, Tuple, Dict, Any, List
from pathlib import Path
import plotly.graph_objects as go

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
    """Validate input data for pipeline requirements."""
    if np.isnan(data).any() or np.isinf(data).any():
        return False, "❌ Data contains NaN or Inf values. Please clean your data before uploading."
    if data.ndim != 2:
        return False, f"❌ Invalid data shape {data.shape}. Expected 2D array (n_trials, n_timepoints)."
    n_trials, n_timepoints = data.shape
    if n_trials < 5:
        return False, f"❌ Insufficient data. Need at least 5 trials. Got {n_trials} trials."
    if n_timepoints < 10:
        return False, f"❌ Insufficient data. Need at least 10 timepoints. Got {n_timepoints} timepoints."
    return True, ""


def load_example_data() -> Tuple[str, str]:
    """Load pre-generated example data."""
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
        return ("✅ Example data loaded successfully!",
                f"📊 Data shape: {data.shape[0]} trials × {data.shape[1]} timepoints")
    except Exception as e:
        logger.error(f"Error loading example data: {e}")
        return f"❌ Error loading example data: {str(e)}", ""


def generate_new_data() -> Tuple[str, str]:
    """Generate new synthetic data."""
    global current_data
    try:
        data = generate_synthetic_data(n_trials=50, n_timepoints=101, seed=None)
        is_valid, error_msg = validate_data(data)
        if not is_valid:
            return error_msg, ""
        current_data = data
        logger.info(f"Generated new synthetic data: shape={data.shape}")
        return ("✅ New synthetic data generated successfully!",
                f"📊 Data shape: {data.shape[0]} trials × {data.shape[1]} timepoints")
    except Exception as e:
        logger.error(f"Error generating data: {e}")
        return f"❌ Error generating data: {str(e)}", ""


def upload_custom_data(file) -> Tuple[str, str]:
    """Load custom data from uploaded .npz file."""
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
        return ("✅ Custom data loaded successfully!",
                f"📊 Data shape: {data.shape[0]} trials × {data.shape[1]} timepoints")
    except Exception as e:
        logger.error(f"Error loading custom data: {e}")
        return f"❌ Error loading custom data: {str(e)}", ""
def run_clustering_pipeline(
    # Wavelet preprocessing
    preprocess_method: str,
    cwt_wavelet: str,
    cwt_scale_max: int,
    dwt_wavelet: str,
    dwt_level: int,
    # PCA / Kernel PCA
    pca_method: str,
    variance_threshold: float,
    max_pcs: int,
    kpca_n_components: int,
    kpca_kernel: str,
    kpca_gamma: float,
    kpca_degree: int,
    kpca_coef0: float,
    # UMAP
    use_umap: bool,
    umap_n_neighbors: int,
    umap_min_dist: float,
    umap_metric: str,
    # DBSCAN
    eps: float,
    min_samples: int,
    # Visualization
    pairplot_max_pcs: int,
    selected_clusters: List[int]
) -> Tuple[Any, Any, Any, Any, str, str, str]:
    """
    Execute full clustering pipeline with all options.

    Returns
    -------
    main_plot : Plotly figure (UMAP scatter or Pairplot)
    timeseries_all : Plotly figure (all clusters)
    timeseries_selected : Plotly figure (selected clusters only)
    scree_plot : Plotly figure (if linear PCA used, else None)
    pca_info : str
    dbscan_info : str
    status_log : str
    """
    global current_data

    if current_data is None:
        error_msg = "❌ No data loaded. Please load data first."
        return None, None, None, None, "", "", error_msg

    try:
        log_messages = []
        working_data = current_data.copy()

        # STEP 1: Wavelet Preprocessing (optional)
        if preprocess_method == "CWT":
            log_messages.append(f"🔄 Applying CWT (wavelet={cwt_wavelet}, scales=1-{cwt_scale_max})...")
            scales = np.arange(1, cwt_scale_max + 1)
            working_data = apply_cwt(working_data, wavelet=cwt_wavelet, scales=scales)
            log_messages.append(f"✅ CWT complete: shape={working_data.shape}")

        elif preprocess_method == "DWT":
            log_messages.append(f"🔄 Applying DWT (wavelet={dwt_wavelet}, level={dwt_level})...")
            working_data = apply_dwt(working_data, wavelet=dwt_wavelet, level=dwt_level)
            log_messages.append(f"✅ DWT complete: shape={working_data.shape}")
        else:
            log_messages.append("⏭️  No wavelet preprocessing")

        # STEP 2: Dimensionality Reduction (PCA or Kernel PCA)
        explained_variance = None
        n_pcs_selected = None
        scree_fig = None

        if pca_method == "Linear PCA":
            log_messages.append("🔄 Running Linear PCA...")
            variance_threshold_decimal = variance_threshold / 100.0
            max_pcs_arg = max_pcs if max_pcs > 0 else None

            pc_data, explained_variance, n_pcs_selected = run_pca(
                working_data,
                variance_threshold=variance_threshold_decimal,
                max_pcs=max_pcs_arg
            )

            cumsum_variance = np.cumsum(explained_variance)
            variance_captured = cumsum_variance[n_pcs_selected - 1] * 100

            pca_info = (
                f"✅ Linear PCA Complete\n"
                f"PCs selected: {n_pcs_selected}\n"
                f"Variance captured: {variance_captured:.2f}%"
            )
            log_messages.append(f"✅ Linear PCA: {n_pcs_selected} PCs, {variance_captured:.2f}% variance")

            # Create scree plot
            scree_fig = create_scree_plot(explained_variance, n_pcs_selected, variance_threshold_decimal)

        else:  # Kernel PCA
            log_messages.append(f"🔄 Running Kernel PCA (kernel={kpca_kernel})...")

            # Use gamma=None to trigger auto calculation if gamma=0
            gamma_val = None if kpca_gamma == 0 else kpca_gamma

            pc_data, n_components = run_kernel_pca(
                working_data,
                n_components=kpca_n_components,
                kernel=kpca_kernel,
                gamma=gamma_val,
                degree=kpca_degree,
                coef0=kpca_coef0
            )

            n_pcs_selected = n_components
            pca_info = (
                f"✅ Kernel PCA Complete\n"
                f"Kernel: {kpca_kernel}\n"
                f"Components: {n_components}"
            )
            log_messages.append(f"✅ Kernel PCA: {n_components} components extracted")

        # STEP 3: Determine PCs for clustering
        if pca_method == "Linear PCA" and explained_variance is not None:
            cumsum_variance = np.cumsum(explained_variance)
            n_pcs_for_clustering = max(10, np.argmax(cumsum_variance >= 0.95) + 1)
            n_pcs_for_clustering = min(n_pcs_for_clustering, n_pcs_selected)
        else:
            # For Kernel PCA, use all components
            n_pcs_for_clustering = min(10, n_pcs_selected)

        pc_data_for_clustering = pc_data[:, :n_pcs_for_clustering]
        log_messages.append(f"📊 Using {n_pcs_for_clustering} components for clustering")

        # STEP 4: Optional UMAP
        if use_umap:
            log_messages.append("🔄 Running UMAP...")
            umap_embedding = run_umap(
                pc_data_for_clustering,
                n_neighbors=umap_n_neighbors,
                min_dist=umap_min_dist,
                metric=umap_metric
            )
            log_messages.append("✅ UMAP complete: 2D embedding created")
            clustering_data = umap_embedding
        else:
            clustering_data = pc_data_for_clustering

        # STEP 5: DBSCAN Clustering
        log_messages.append("🔄 Running DBSCAN...")
        labels = run_dbscan(clustering_data, eps=eps, min_samples=min_samples)

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)

        dbscan_info = (
            f"✅ DBSCAN Complete\n"
            f"Clusters: {n_clusters}\n"
            f"Noise points: {n_noise}"
        )
        log_messages.append(f"✅ DBSCAN: {n_clusters} clusters, {n_noise} noise points")

        # Warnings
        if n_clusters == 0:
            log_messages.append("⚠️ All points are noise. Try decreasing eps or min_samples.")
        elif n_clusters == 1:
            log_messages.append("⚠️ Only 1 cluster found. Consider adjusting parameters.")

        # STEP 6: Visualization
        log_messages.append("🔄 Generating visualizations...")

        # Main plot: UMAP scatter or PC pairplot
        if use_umap:
            main_plot = create_pc_scatter_plot(umap_embedding, labels)
            log_messages.append("✅ UMAP scatter plot created")
        else:
            main_plot = create_pairplot(pc_data, labels, max_pcs=pairplot_max_pcs)
            log_messages.append(f"✅ Pairplot created ({pairplot_max_pcs} PCs)")

        # Time series plots
        timeseries_all = create_timeseries_overlay(current_data, labels)

        # Cluster-specific plot
        if selected_clusters and len(selected_clusters) > 0:
            timeseries_selected = create_cluster_specific_timeseries(
                current_data, labels, selected_clusters
            )
            log_messages.append(f"✅ Cluster-specific plot created for {selected_clusters}")
        else:
            # Return empty plot if no clusters selected
            timeseries_selected = go.Figure()
            timeseries_selected.update_layout(
                title="No clusters selected",
                template='plotly_white'
            )

        log_messages.append("✅ All visualizations complete")
        log_messages.append("🎉 Pipeline execution successful!")

        status_log = "\n".join(log_messages)

        return main_plot, timeseries_all, timeseries_selected, scree_fig, pca_info, dbscan_info, status_log

    except Exception as e:
        import traceback
        logger.error(f"Pipeline error: {e}")
        logger.error(traceback.format_exc())
        error_msg = f"❌ Pipeline error: {str(e)}"
        return None, None, None, None, "", "", error_msg


# Build Gradio Interface
with gr.Blocks(title="Time-Series Clustering", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🌊 Time-Series Clustering Application
    
    Advanced clustering with wavelet preprocessing, PCA/Kernel PCA, UMAP, and DBSCAN
    """)

    with gr.Row():
        with gr.Column(scale=1, min_width=400):
            # Make left panel scrollable with max height
            with gr.Column(elem_id="left-panel"):
                gr.HTML("""
                <style>
                    #left-panel {
                        max-height: 85vh;
                        overflow-y: auto;
                        padding-right: 10px;
                    }
                </style>
                """)
                # SECTION A: Data Source (Always visible)
                gr.Markdown("## 📂 Data Source")
                data_source = gr.Radio(
                    choices=["Use Pre-Generated Example Data", "Generate New Synthetic Data", "Upload Custom Data (.npz)"],
                    value="Use Pre-Generated Example Data",
                    label="Select Data Source"
                )
                upload_file = gr.File(label="Upload .npz file", file_types=[".npz"], visible=False)
                load_button = gr.Button("📥 Load Data", variant="primary")
                data_status = gr.Textbox(label="Status", interactive=False, lines=1)
                data_info = gr.Textbox(label="Data Info", interactive=False, lines=1)

                # SECTION A2: Advanced Settings (Collapsible)
                gr.Markdown("---")
                with gr.Accordion("⚙️ Advanced Settings", open=False):
                    gr.Markdown("**Adjust slider ranges for different scenarios**")

                    with gr.Row():
                        with gr.Column():
                            gr.Markdown("**CWT Settings**")
                            cwt_scale_min = gr.Number(value=16, label="CWT Scale Min", precision=0)
                            cwt_scale_max_limit = gr.Number(value=128, label="CWT Scale Max", precision=0)

                            gr.Markdown("**DWT Settings**")
                            dwt_level_max = gr.Number(value=5, label="DWT Max Level", precision=0)

                            gr.Markdown("**Linear PCA Settings**")
                            pca_variance_min = gr.Number(value=50, label="Variance % Min", precision=0)
                            pca_variance_max = gr.Number(value=99, label="Variance % Max", precision=0)
                            pca_max_pcs_limit = gr.Number(value=20, label="Max PCs Limit", precision=0)

                        with gr.Column():
                            gr.Markdown("**Kernel PCA Settings**")
                            kpca_components_min = gr.Number(value=5, label="kPCA Components Min", precision=0)
                            kpca_components_max = gr.Number(value=30, label="kPCA Components Max", precision=0)
                            kpca_gamma_max = gr.Number(value=1.0, label="kPCA Gamma Max")
                            kpca_degree_max = gr.Number(value=5, label="Poly Degree Max", precision=0)

                            gr.Markdown("**UMAP Settings**")
                            umap_neighbors_min = gr.Number(value=5, label="n_neighbors Min", precision=0)
                            umap_neighbors_max = gr.Number(value=50, label="n_neighbors Max", precision=0)

                            gr.Markdown("**DBSCAN Settings**")
                            eps_min = gr.Number(value=0.1, label="eps Min")
                            eps_max = gr.Number(value=8.0, label="eps Max")
                            eps_step = gr.Number(value=0.1, label="eps Step")

                    apply_ranges_button = gr.Button("✅ Apply Range Settings", variant="secondary", size="sm")
                    range_status = gr.Textbox(label="Settings Status", interactive=False, lines=1, value="Default ranges active")

                # SECTION B: Wavelet Preprocessing
                gr.Markdown("---\n## ⚗️ Preprocessing")
                preprocess_method = gr.Radio(
                    choices=["None", "CWT", "DWT"],
                    value="None",
                    label="Wavelet Transform"
                )
                cwt_wavelet = gr.Dropdown(choices=["morl", "mexh", "gaus1", "gaus2"], value="morl", label="CWT Wavelet", visible=False)
                cwt_scale_max_slider = gr.Slider(minimum=16, maximum=128, value=64, step=16, label="CWT Max Scale", visible=False)
                dwt_wavelet = gr.Dropdown(choices=["haar", "db4", "db8", "sym4", "sym8"], value="db4", label="DWT Wavelet", visible=False)
                dwt_level = gr.Slider(minimum=1, maximum=5, value=3, step=1, label="DWT Level", visible=False)

                # SECTION C: Dimensionality Reduction
                gr.Markdown("---\n## 📐 Dimensionality Reduction")
                pca_method = gr.Radio(choices=["Linear PCA", "Kernel PCA"], value="Linear PCA", label="PCA Method")

                # Linear PCA controls
                variance_slider = gr.Slider(minimum=50, maximum=99, value=90, step=1, label="Variance Threshold (%)", visible=True)
                max_pcs_slider = gr.Slider(minimum=0, maximum=20, value=0, step=1, label="Max PCs (0=unlimited)", visible=True)

                # Kernel PCA controls
                kpca_n_components = gr.Slider(minimum=5, maximum=30, value=10, step=1, label="Kernel PCA Components", visible=False)
                kpca_kernel = gr.Dropdown(choices=["rbf", "poly"], value="rbf", label="Kernel Type", visible=False)
                kpca_gamma = gr.Number(value=0, label="Gamma (0=auto)", visible=False)
                kpca_degree = gr.Slider(minimum=2, maximum=5, value=3, step=1, label="Poly Degree", visible=False)
                kpca_coef0 = gr.Number(value=1.0, label="Poly coef0", visible=False)

                # SECTION D: UMAP
                gr.Markdown("---\n## 🗺️ UMAP (Optional)")
                use_umap_checkbox = gr.Checkbox(label="Use UMAP", value=False)
                umap_n_neighbors = gr.Slider(minimum=5, maximum=50, value=15, step=1, label="n_neighbors", visible=False)
                umap_min_dist = gr.Slider(minimum=0.0, maximum=1.0, value=0.1, step=0.05, label="min_dist", visible=False)
                umap_metric = gr.Dropdown(choices=["euclidean", "manhattan", "cosine"], value="euclidean", label="Metric", visible=False)

                # SECTION E: DBSCAN
                gr.Markdown("---\n## 🎯 DBSCAN")
                eps_slider = gr.Slider(minimum=0.1, maximum=8.0, value=0.5, step=0.1, label="eps")
                min_samples_slider = gr.Slider(minimum=2, maximum=10, value=3, step=1, label="min_samples")

                # SECTION F: Visualization
                gr.Markdown("---\n## 📊 Visualization")
                pairplot_max_pcs = gr.Slider(minimum=2, maximum=10, value=5, step=1, label="Pairplot Max PCs")
                cluster_selector = gr.CheckboxGroup(choices=[], label="Select Clusters", info="Multi-select clusters for specific plot")

                run_button = gr.Button("🚀 Run Clustering", variant="primary", size="lg")
                pca_info_box = gr.Textbox(label="PCA Summary", interactive=False, lines=2)
                dbscan_info_box = gr.Textbox(label="DBSCAN Summary", interactive=False, lines=2)

        with gr.Column(scale=2, elem_id="right-panel"):
            gr.HTML("""
            <style>
                #right-panel {
                    position: sticky;
                    top: 0;
                    max-height: 95vh;
                    overflow-y: auto;
                }
            </style>
            """)
            gr.Markdown("## 📊 Results")
            with gr.Tabs():
                with gr.Tab("UMAP/Pairplot"):
                    main_plot = gr.Plot(label="Main Visualization")
                with gr.Tab("All Clusters"):
                    timeseries_all_plot = gr.Plot(label="All Time Series")
                with gr.Tab("Selected Clusters"):
                    timeseries_selected_plot = gr.Plot(label="Selected Clusters")
                with gr.Tab("Scree Plot"):
                    scree_plot = gr.Plot(label="PCA Variance")
            status_log_box = gr.Textbox(label="Pipeline Log", interactive=False, lines=8, max_lines=15)

    # Event handlers
    def update_upload_visibility(choice):
        return gr.update(visible=(choice == "Upload Custom Data (.npz)"))

    def update_wavelet_controls(method):
        if method == "CWT":
            return [gr.update(visible=True)] * 2 + [gr.update(visible=False)] * 2
        elif method == "DWT":
            return [gr.update(visible=False)] * 2 + [gr.update(visible=True)] * 2
        else:
            return [gr.update(visible=False)] * 4

    def update_pca_controls(method):
        if method == "Linear PCA":
            return [gr.update(visible=True)] * 2 + [gr.update(visible=False)] * 5
        else:  # Kernel PCA
            return [gr.update(visible=False)] * 2 + [gr.update(visible=True)] * 5

    def update_umap_visibility(use_umap):
        return [gr.update(visible=use_umap)] * 3

    def update_cluster_selector(pca_info, dbscan_info):
        """Update cluster selector choices based on clustering results"""
        try:
            # Parse number of clusters from dbscan_info
            if "Clusters:" in dbscan_info:
                n_clusters_line = [line for line in dbscan_info.split('\n') if 'Clusters:' in line][0]
                n_clusters = int(n_clusters_line.split(':')[1].strip())
                choices = [f"Cluster {i}" for i in range(n_clusters)] + ["Noise (-1)"]
                return gr.update(choices=choices, value=[])
        except:
            pass
        return gr.update(choices=[], value=[])

    def update_slider_ranges(cwt_min, cwt_max, dwt_max, pca_var_min, pca_var_max, pca_max_pcs,
                            kpca_min, kpca_max, kpca_gamma, kpca_deg, umap_min, umap_max,
                            eps_min_val, eps_max_val, eps_step_val):
        """Update all slider ranges based on advanced settings"""
        return [
            gr.update(minimum=int(cwt_min), maximum=int(cwt_max)),  # cwt_scale_max slider
            gr.update(minimum=1, maximum=int(dwt_max)),  # dwt_level slider
            gr.update(minimum=int(pca_var_min), maximum=int(pca_var_max)),  # variance_slider
            gr.update(minimum=0, maximum=int(pca_max_pcs)),  # max_pcs_slider
            gr.update(minimum=int(kpca_min), maximum=int(kpca_max)),  # kpca_n_components
            gr.update(minimum=0, maximum=float(kpca_gamma)),  # kpca_gamma (Number input)
            gr.update(minimum=2, maximum=int(kpca_deg)),  # kpca_degree
            gr.update(minimum=int(umap_min), maximum=int(umap_max)),  # umap_n_neighbors
            gr.update(minimum=float(eps_min_val), maximum=float(eps_max_val), step=float(eps_step_val))  # eps_slider
        ]

    def handle_load_data(choice, file):
        if choice == "Use Pre-Generated Example Data":
            return load_example_data()
        elif choice == "Generate New Synthetic Data":
            return generate_new_data()
        else:
            return upload_custom_data(file)

    def run_pipeline_wrapper(*args):
        """Wrapper to handle cluster selection conversion"""
        *other_args, selected_cluster_names = args
        # Convert cluster names to integers
        selected_clusters = []
        for name in selected_cluster_names:
            if "Noise" in name:
                selected_clusters.append(-1)
            else:
                selected_clusters.append(int(name.split()[-1]))
        return run_clustering_pipeline(*other_args, selected_clusters)

    # Connect events
    data_source.change(fn=update_upload_visibility, inputs=[data_source], outputs=[upload_file])
    preprocess_method.change(fn=update_wavelet_controls, inputs=[preprocess_method],
                             outputs=[cwt_wavelet, cwt_scale_max_slider, dwt_wavelet, dwt_level])
    pca_method.change(fn=update_pca_controls, inputs=[pca_method],
                     outputs=[variance_slider, max_pcs_slider, kpca_n_components, kpca_kernel, kpca_gamma, kpca_degree, kpca_coef0])
    use_umap_checkbox.change(fn=update_umap_visibility, inputs=[use_umap_checkbox],
                             outputs=[umap_n_neighbors, umap_min_dist, umap_metric])
    load_button.click(fn=handle_load_data, inputs=[data_source, upload_file], outputs=[data_status, data_info])

    # Apply range settings
    apply_ranges_button.click(
        fn=update_slider_ranges,
        inputs=[
            cwt_scale_min, cwt_scale_max_limit, dwt_level_max,
            pca_variance_min, pca_variance_max, pca_max_pcs_limit,
            kpca_components_min, kpca_components_max, kpca_gamma_max, kpca_degree_max,
            umap_neighbors_min, umap_neighbors_max,
            eps_min, eps_max, eps_step
        ],
        outputs=[
            cwt_scale_max_slider, dwt_level, variance_slider, max_pcs_slider,
            kpca_n_components, kpca_gamma, kpca_degree, umap_n_neighbors, eps_slider
        ]
    ).then(
        fn=lambda: "✅ Ranges updated successfully!",
        inputs=[],
        outputs=[range_status]
    )
    
    run_button.click(
        fn=run_pipeline_wrapper,
        inputs=[
            preprocess_method, cwt_wavelet, cwt_scale_max_slider, dwt_wavelet, dwt_level,
            pca_method, variance_slider, max_pcs_slider, kpca_n_components, kpca_kernel, kpca_gamma, kpca_degree, kpca_coef0,
            use_umap_checkbox, umap_n_neighbors, umap_min_dist, umap_metric,
            eps_slider, min_samples_slider,
            pairplot_max_pcs, cluster_selector
        ],
        outputs=[main_plot, timeseries_all_plot, timeseries_selected_plot, scree_plot, pca_info_box, dbscan_info_box, status_log_box]
    ).then(
        fn=update_cluster_selector,
        inputs=[pca_info_box, dbscan_info_box],
        outputs=[cluster_selector]
    )


def main():
    """Main entry point for the application."""
    logger.info("Starting Time-Series Clustering Application")
    demo.launch(share=False, server_name="127.0.0.1", server_port=7860, inbrowser=True)


if __name__ == "__main__":
    main()
