# Time-Series Clustering Toolbox

Advanced clustering application with wavelet preprocessing, PCA/Kernel PCA, UMAP, and multiple clustering algorithms (DBSCAN, MiniBatch KMeans, Spectral Clustering, HDBSCAN).

## Features

- **Wavelet Preprocessing:** CWT and DWT with multiple wavelet families (Morlet, Mexican Hat, Haar, Daubechies, etc.)
- **Dimensionality Reduction:** Linear PCA, Kernel PCA (RBF, Polynomial, Sigmoid), and UMAP
- **Multiple Clustering Algorithms:**
  - DBSCAN (density-based)
  - MiniBatch KMeans (partitioning-based)
  - Spectral Clustering (graph-based)
  - HDBSCAN (hierarchical density-based)
- **Interactive Visualizations:**
  - UMAP/PC scatter plots with proper axis labels
  - Pairplots with seaborn KDE on diagonal and corner=True
  - Time-series overlay plots colored by cluster
  - Cluster-specific time-series plots
- **Real-time Parameter Tuning:** Dynamic controls that show/hide based on selected methods
- **Advanced Settings:** Customize parameter ranges for all methods

## Requirements

- Python 3.11 or higher
- **Either** UV package manager **or** Conda (instructions for both below)

## Installation

### Option 1: Using Conda (Recommended for most users)

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/wave_sorting.git
cd wave_sorting

# Create conda environment
conda env create -f environment.yml

# Activate environment
conda activate wave-sorting

# Run the application
python app.py
```

### Option 2: Using UV (if you have UV installed)

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/wave_sorting.git
cd wave_sorting

# Install dependencies with UV
uv sync

# If uv is not in PATH, use full path:
~/.local/bin/uv sync

# Run the application
uv run python app.py
# Or: ~/.local/bin/uv run python app.py
```

**Dependencies installed:**
- numpy (≥1.24.0)
- pandas (≥2.0.0)
- scikit-learn (≥1.3.0)
- scipy (≥1.11.0)
- matplotlib (≥3.7.0)
- seaborn (≥0.12.0)
- plotly (≥5.14.0)
- gradio (≥4.0.0)
- umap-learn (≥0.5.3)
- pywavelets (≥1.4.0)
- hdbscan (≥0.8.33)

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

### Conda-Specific Issues

**Issue: "Port 7860 already in use"**

**Solution:** Kill the existing process:
```bash
# On Mac/Linux:
lsof -i :7860 | grep LISTEN | awk '{print $2}' | xargs kill

# On Windows:
netstat -ano | findstr :7860
taskkill /PID <PID_NUMBER> /F
```

**Issue: "Conda environment conflicts"**

**Solution:** Remove and recreate environment:
```bash
conda env remove -n wave-sorting
conda env create -f environment.yml
conda activate wave-sorting
```

**Issue: "Package not found in conda channels"**

**Solution:** Some packages might need pip within conda:
```bash
conda activate wave-sorting
pip install hdbscan  # or any other missing package
```

### UV-Specific Issues

**Issue: "UV command not found"**

**Solution:** UV is typically installed at `~/.local/bin/uv`. Use the full path:
```bash
~/.local/bin/uv sync
~/.local/bin/uv run python app.py
```

Or permanently add to PATH in your shell config (`~/.bashrc` or `~/.zshrc`):
```bash
export PATH="$HOME/.local/bin:$PATH"
```

### General Issues

**Issue: "Example data file not found"**

**Solution:** Generate the example data file:
```bash
# With conda:
python data_generation.py

# With UV:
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
