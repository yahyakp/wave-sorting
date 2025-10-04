# Time-Series Clustering Application

Interactive data analysis application for clustering time-series measurements using PCA dimensionality reduction and DBSCAN clustering, with real-time parameter tuning via a Gradio web interface.

## Features

- **Multiple Data Sources:** Load pre-generated example data, generate new synthetic data, or upload custom datasets
- **PCA Dimensionality Reduction:** Configurable variance threshold and maximum PC constraints
- **DBSCAN Clustering:** Tunable epsilon and min_samples parameters for flexible clustering
- **Interactive Visualizations:**
  - PC space scatter plot (PC1 vs PC2) with cluster coloring
  - Time-series overlay plot showing all trials colored by cluster
  - Scree plot displaying explained variance per component
- **Real-time Parameter Tuning:** Adjust parameters and immediately see updated results
- **Robust Error Handling:** Comprehensive validation with clear error messages

## Requirements

- Python 3.11
- UV package manager (for environment and dependency management)

## Installation

### 1. Clone or Download the Project

```bash
cd /path/to/wave_sorting
```

### 2. Sync Dependencies with UV

The project includes:
- `pyproject.toml` - Modern Python project configuration
- `.python-version` - Specifies Python 3.11

UV will automatically use Python 3.11 and install all dependencies:

```bash
# One command to set up everything
uv sync

# If uv is not in PATH, use full path:
~/.local/bin/uv sync
```

This automatically installs:
- numpy (≥1.24.0)
- pandas (≥2.0.0)
- scikit-learn (≥1.3.0)
- scipy (≥1.11.0)
- matplotlib (≥3.7.0)
- seaborn (≥0.12.0)
- plotly (≥5.14.0)
- gradio (≥4.0.0)

## Usage

### Starting the Application

```bash
# Modern UV way (recommended)
uv run python app.py

# Or if uv is not in PATH:
~/.local/bin/uv run python app.py

# Traditional way (also works)
source .venv/bin/activate
python app.py
```

The application will start a local web server at `http://127.0.0.1:7860`

### Using the Interface

#### Step 1: Load Data

**Option A: Use Pre-Generated Example Data** (Default)
- Select "Use Pre-Generated Example Data"
- Click "📥 Load Data"
- This loads 50 synthetic trials with 4 distinct behavior patterns

**Option B: Generate New Synthetic Data**
- Select "Generate New Synthetic Data"
- Click "📥 Load Data"
- Creates fresh synthetic data with randomized parameters

**Option C: Upload Custom Data**
- Select "Upload Custom Data (.npz)"
- Upload a `.npz` file containing a `'trials'` key
- Data must be 2D array: shape `(n_trials, n_timepoints)`
- Click "📥 Load Data"

#### Step 2: Configure PCA Parameters

- **Variance Threshold (%):** Set cumulative variance threshold (50-99%)
  - Default: 90%
  - Higher values retain more PCs for greater detail

- **Max PCs to Retain:** Hard cap on number of components (0 = no limit)
  - Default: 0 (unlimited)
  - Useful for limiting computation or enforcing dimensionality

#### Step 3: Configure DBSCAN Parameters

- **eps (Epsilon):** Maximum distance for neighborhood (0.1-2.0)
  - Default: 0.5
  - Smaller values create more, tighter clusters
  - Larger values merge clusters together

- **min_samples:** Minimum samples per cluster core (2-10)
  - Default: 3
  - Higher values require denser clusters
  - Lower values allow sparser clusters

#### Step 4: Run Clustering

- Click "🚀 Run Clustering"
- View results in three tabs:
  - **PC Space:** Scatter plot of trials in PC1-PC2 space
  - **Time Series:** All original time series colored by cluster
  - **Scree Plot:** Variance explained by each PC

#### Step 5: Iterate

- Adjust PCA or DBSCAN parameters
- Click "🚀 Run Clustering" again to see updated results
- Explore different parameter combinations to find optimal clustering

### Preparing Custom Data

To upload your own data:

1. Organize your time series into a 2D NumPy array:
   - Shape: `(n_trials, n_timepoints)`
   - Each row is one time series
   - Data type: `float32` or `float64`

2. Save as `.npz` file:

```python
import numpy as np

# Your data: shape (n_trials, n_timepoints)
my_data = np.array([...])  # Your time series data

# Save with 'trials' key
np.savez('my_data.npz', trials=my_data)
```

3. Upload via the interface

**Data Requirements:**
- At least 5 trials
- At least 10 timepoints per trial
- No NaN or Inf values
- 2D array format

## Project Structure

```
wave_sorting/
├── app.py                  # Main Gradio application (entry point)
├── pipeline.py             # Core analysis functions (PCA, DBSCAN, plotting)
├── data_generation.py      # Synthetic data generator
├── pyproject.toml          # Project configuration and dependencies (UV)
├── requirements.txt        # Legacy requirements file (for reference)
├── README.md               # This file
├── example_data.npz        # Pre-generated sample dataset (50 × 101)
├── .python-version         # Python version specification (3.11)
├── .gitignore              # Git ignore patterns
├── .venv/                  # Virtual environment (created by UV)
└── tests/                  # Test fixtures
    ├── test_valid.npz      # Valid .npz test file
    └── test_wrong_key.npz  # Invalid .npz test file
```

### File Descriptions

- **`app.py`**: Gradio web interface with UI components, event handlers, and data validation
- **`pipeline.py`**: Core pipeline functions for PCA, DBSCAN, and Plotly visualization generation
- **`data_generation.py`**: Generates synthetic time series with four behavior categories:
  1. Clean oscillations (varying frequencies)
  2. Damped oscillations (exponential decay)
  3. Amplitude modulated signals
  4. Outliers (random walks, flat lines, noise)
- **`example_data.npz`**: Pre-generated dataset for immediate testing (seed=42)

## Example Workflow

### Quick Start Example

1. **Launch the application:**
   ```bash
   uv run python app.py
   ```

2. **Load example data:**
   - Keep "Use Pre-Generated Example Data" selected
   - Click "📥 Load Data"
   - Status shows: "✅ Example data loaded successfully!"

3. **Run with defaults:**
   - Click "🚀 Run Clustering" (using default parameters)
   - View results in the three visualization tabs

4. **Experiment with parameters:**
   - Try eps=0.3 (tighter clusters) → "🚀 Run Clustering"
   - Try eps=1.0 (looser clusters) → "🚀 Run Clustering"
   - Adjust variance threshold to 95% → "🚀 Run Clustering"

### Advanced Example: Finding Optimal Parameters

1. Start with default parameters and run clustering
2. Check the PC Space plot:
   - Are clusters well-separated or overlapping?
   - Are there many noise points (gray)?
3. If too many noise points: **decrease eps** or **decrease min_samples**
4. If clusters are merged: **decrease eps**
5. If too many small clusters: **increase eps** or **increase min_samples**
6. Check Scree Plot:
   - If only 2-3 PCs selected but cumulative variance is low: **decrease variance threshold**
   - If many PCs selected: consider **setting max PCs cap** for cleaner results

## Troubleshooting

### Issue: "UV command not found"

**Solution:** UV is typically installed at `~/.local/bin/uv`. Use the full path:
```bash
~/.local/bin/uv sync
~/.local/bin/uv run python app.py
```

Or permanently add to PATH in your shell config (`~/.bashrc` or `~/.zshrc`):
```bash
export PATH="$HOME/.local/bin:$PATH"
```

### Issue: "Example data file not found"

**Solution:** Generate the example data file:
```bash
uv run python data_generation.py
```

### Issue: "Invalid .npz file. Expected key 'trials' not found"

**Solution:** Your uploaded file must contain a `'trials'` key. Check with:
```python
import numpy as np
loaded = np.load('your_file.npz')
print(loaded.keys())  # Should include 'trials'
```

### Issue: "All points classified as noise"

**Solution:** Your eps value is too small. Try:
- Increasing eps (e.g., from 0.5 to 1.0)
- Decreasing min_samples (e.g., from 3 to 2)

### Issue: "Only 1 cluster found"

**Solution:** Your eps value is too large. Try:
- Decreasing eps (e.g., from 1.0 to 0.5 or 0.3)
- Increasing min_samples (e.g., from 3 to 5)

### Issue: Application runs slowly

**Solution:**
- Reduce the number of PCs by setting "Max PCs to Retain" to 5-10
- Use smaller datasets (< 200 trials recommended for interactive use)
- Reduce variance threshold to select fewer PCs

## Technical Notes

### Data Preprocessing

- Time series are automatically standardized (mean=0, std=1 per timepoint) before PCA
- This ensures all timepoints contribute equally to principal components
- Original (non-standardized) data is used for time-series overlay plots

### Clustering Methodology

This application uses a dimensionality reduction + clustering approach inspired by spike sorting:

1. **PCA** reduces high-dimensional time series to a lower-dimensional representation
2. **DBSCAN** identifies dense regions in PC space as clusters
3. Noise points (label -1) represent outliers or ambiguous trials

### Distance Metric

DBSCAN uses **Euclidean distance** in PC space. This is appropriate when:
- Time series have been standardized
- PCs capture the dominant variation modes
- Cluster shapes are roughly convex

For non-convex clusters, consider alternative approaches (e.g., spectral clustering, HDBSCAN).

## License

This project is provided as-is for educational and research purposes.

## Acknowledgments

Clustering methodology inspired by spike sorting techniques in neuroscience data analysis.
