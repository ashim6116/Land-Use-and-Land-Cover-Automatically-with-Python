"""
Automatic Sentinel-2 LULC Classification
==========================================
A production-ready Streamlit application that performs unsupervised Land
Use / Land Cover (LULC) classification on a 12-band Sentinel-2 Surface
Reflectance GeoTIFF (exported from Google Earth Engine).

Workflow: Rasterio ingestion -> spectral index computation -> feature
stacking -> invalid pixel masking -> standardization -> PCA -> KMeans ->
automatic cluster interpretation -> classified raster -> visualization ->
area statistics -> downloadable GeoTIFF / PNG outputs.

Author: GIS / Remote Sensing / ML Engineering Team
"""

import io
import os
import tempfile
from typing import Dict, Optional, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from matplotlib.colors import ListedColormap
from rasterio.io import MemoryFile
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EPSILON: float = 1e-8
EXPECTED_BAND_COUNT: int = 12

BAND_NAMES = [
    "B1", "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B9", "B11", "B12",
]

# 0-based band indices (matches order in the GeoTIFF)
BAND_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(BAND_NAMES)}

FEATURE_NAMES = BAND_NAMES + ["NDVI", "NDWI", "NDBI"]

CLASS_IDS: Dict[str, int] = {
    "NoData": 0,
    "Water": 1,
    "Built-up": 2,
    "Bare/Open Land": 3,
    "Dense Vegetation": 4,
    "Sparse Vegetation": 5,
    "Mixed Built-up": 6,
}

CLASS_COLORS: Dict[str, str] = {
    "NoData": "black",
    "Water": "blue",
    "Built-up": "red",
    "Bare/Open Land": "sandybrown",
    "Dense Vegetation": "darkgreen",
    "Sparse Vegetation": "lightgreen",
    "Mixed Built-up": "orange",
}

PROGRESS_STEPS = [
    "Reading raster",
    "Validating image",
    "Extracting bands",
    "Calculating NDVI",
    "Calculating NDWI",
    "Calculating NDBI",
    "Building feature stack",
    "Removing invalid pixels",
    "Scaling",
    "Running PCA",
    "Running KMeans",
    "Interpreting clusters",
    "Generating LULC raster",
    "Rendering map",
    "Exporting GeoTIFF",
    "Finished",
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class RasterValidationError(Exception):
    """Raised when the uploaded raster fails validation checks."""


class ClassificationError(Exception):
    """Raised when the classification pipeline cannot proceed."""


# ---------------------------------------------------------------------------
# Data classes / containers (using plain dict-like returns for simplicity)
# ---------------------------------------------------------------------------

def read_raster(file_bytes: bytes) -> Tuple[np.ndarray, dict, str]:
    """Read a GeoTIFF from raw bytes using Rasterio.

    Args:
        file_bytes: Raw bytes of the uploaded GeoTIFF file.

    Returns:
        A tuple of (stacked bands array [bands, rows, cols], rasterio
        profile dictionary, human readable datatype string).

    Raises:
        RasterValidationError: If the file cannot be opened or is corrupt.
    """
    try:
        with MemoryFile(file_bytes) as memfile:
            with memfile.open() as dataset:
                array = dataset.read()  # shape: (bands, rows, cols)
                profile = dataset.profile.copy()
                dtype_str = str(dataset.dtypes[0])
                profile["_nodata"] = dataset.nodata
                profile["_bounds"] = dataset.bounds
                profile["_res"] = dataset.res
        return array, profile, dtype_str
    except rasterio.errors.RasterioIOError as exc:
        raise RasterValidationError(
            "The uploaded file could not be read. It may be corrupted or "
            "not a valid GeoTIFF."
        ) from exc
    except Exception as exc:  # noqa: BLE001 - surface a friendly message
        raise RasterValidationError(
            f"Unexpected error while reading the raster: {exc}"
        ) from exc


def validate_raster(array: np.ndarray) -> None:
    """Validate that the raster matches the expected 12-band Sentinel-2 structure.

    Args:
        array: Raster array of shape (bands, rows, cols).

    Raises:
        RasterValidationError: If band count, dimensions, or content are invalid.
    """
    if array.ndim != 3:
        raise RasterValidationError(
            "The uploaded raster does not have the expected 3D structure "
            "(bands, rows, cols)."
        )

    n_bands, rows, cols = array.shape

    if n_bands != EXPECTED_BAND_COUNT:
        raise RasterValidationError(
            f"Expected exactly {EXPECTED_BAND_COUNT} Sentinel-2 bands but "
            f"found {n_bands}. This application only supports 12-band "
            f"Sentinel-2 Surface Reflectance composites (B1-B9, B11, B12)."
        )

    if rows == 0 or cols == 0:
        raise RasterValidationError("The raster is empty (zero width or height).")

    if array.size == 0:
        raise RasterValidationError("The raster contains no data.")

    if not np.isfinite(array.astype(np.float64)).any():
        raise RasterValidationError(
            "The raster does not contain any finite (valid) pixel values."
        )


def extract_bands(array: np.ndarray) -> Dict[str, np.ndarray]:
    """Extract the key spectral bands used for index computation.

    Args:
        array: Raster array of shape (12, rows, cols).

    Returns:
        Dictionary mapping band alias ('blue', 'green', 'red', 'nir',
        'swir1') to 2D float32 arrays.
    """
    bands = {
        "blue": array[BAND_INDEX["B2"]].astype(np.float32),
        "green": array[BAND_INDEX["B3"]].astype(np.float32),
        "red": array[BAND_INDEX["B4"]].astype(np.float32),
        "nir": array[BAND_INDEX["B8"]].astype(np.float32),
        "swir1": array[BAND_INDEX["B11"]].astype(np.float32),
    }
    return bands


def calculate_ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """Calculate the Normalized Difference Vegetation Index.

    NDVI = (NIR - RED) / (NIR + RED)

    Args:
        nir: NIR band array.
        red: Red band array.

    Returns:
        NDVI array (float32), with epsilon-protected division.
    """
    denominator = nir + red
    denominator = np.where(np.abs(denominator) < EPSILON, EPSILON, denominator)
    ndvi = (nir - red) / denominator
    return ndvi.astype(np.float32)


def calculate_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Calculate the Normalized Difference Water Index.

    NDWI = (GREEN - NIR) / (GREEN + NIR)

    Args:
        green: Green band array.
        nir: NIR band array.

    Returns:
        NDWI array (float32), with epsilon-protected division.
    """
    denominator = green + nir
    denominator = np.where(np.abs(denominator) < EPSILON, EPSILON, denominator)
    ndwi = (green - nir) / denominator
    return ndwi.astype(np.float32)


def calculate_ndbi(swir1: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Calculate the Normalized Difference Built-up Index.

    NDBI = (SWIR1 - NIR) / (SWIR1 + NIR)

    Args:
        swir1: SWIR1 band array.
        nir: NIR band array.

    Returns:
        NDBI array (float32), with epsilon-protected division.
    """
    denominator = swir1 + nir
    denominator = np.where(np.abs(denominator) < EPSILON, EPSILON, denominator)
    ndbi = (swir1 - nir) / denominator
    return ndbi.astype(np.float32)


def build_feature_stack(
    array: np.ndarray, ndvi: np.ndarray, ndwi: np.ndarray, ndbi: np.ndarray
) -> np.ndarray:
    """Build the full 15-feature stack (12 Sentinel bands + 3 indices).

    Args:
        array: Raw Sentinel-2 raster array (12, rows, cols).
        ndvi: NDVI array (rows, cols).
        ndwi: NDWI array (rows, cols).
        ndbi: NDBI array (rows, cols).

    Returns:
        Feature stack array of shape (15, rows, cols), float32.
    """
    bands_float = array.astype(np.float32)
    stack = np.concatenate(
        [bands_float, ndvi[np.newaxis, ...], ndwi[np.newaxis, ...], ndbi[np.newaxis, ...]],
        axis=0,
    )
    return stack


def build_valid_mask(
    feature_stack: np.ndarray, nodata_value: Optional[float]
) -> np.ndarray:
    """Create a boolean mask of valid pixels (no NaN/Inf/NoData/all-zero).

    Args:
        feature_stack: Feature stack of shape (15, rows, cols).
        nodata_value: The dataset's NoData value, if defined.

    Returns:
        2D boolean array (rows, cols) where True indicates a valid pixel.
    """
    finite_mask = np.isfinite(feature_stack).all(axis=0)

    if nodata_value is not None:
        nodata_mask = np.any(feature_stack == nodata_value, axis=0)
    else:
        nodata_mask = np.zeros(feature_stack.shape[1:], dtype=bool)

    # Consider a pixel invalid if ALL original spectral bands are exactly zero
    original_bands = feature_stack[:EXPECTED_BAND_COUNT]
    zero_mask = np.all(original_bands == 0, axis=0)

    valid_mask = finite_mask & (~nodata_mask) & (~zero_mask)
    return valid_mask


def scale_features(feature_matrix: np.ndarray) -> Tuple[np.ndarray, StandardScaler]:
    """Standardize features to zero mean and unit variance.

    Args:
        feature_matrix: 2D array of shape (n_valid_pixels, n_features).

    Returns:
        Tuple of (scaled feature matrix, fitted StandardScaler instance).
    """
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feature_matrix)
    return scaled, scaler


def apply_pca(scaled_features: np.ndarray) -> Tuple[np.ndarray, PCA]:
    """Apply PCA retaining 95% of the explained variance.

    Args:
        scaled_features: 2D standardized feature array (n_pixels, n_features).

    Returns:
        Tuple of (PCA-transformed array, fitted PCA instance).

    Raises:
        ClassificationError: If PCA fails (e.g., too few samples).
    """
    try:
        pca = PCA(n_components=0.95, random_state=42)
        transformed = pca.fit_transform(scaled_features)
        return transformed, pca
    except Exception as exc:  # noqa: BLE001
        raise ClassificationError(f"PCA failed: {exc}") from exc


def run_kmeans(pca_features: np.ndarray, n_clusters: int) -> np.ndarray:
    """Run KMeans clustering on the PCA-reduced feature space.

    Args:
        pca_features: PCA-transformed feature array (n_pixels, n_components).
        n_clusters: Number of clusters to form.

    Returns:
        1D array of cluster labels (n_pixels,).

    Raises:
        ClassificationError: If KMeans fails or too few samples exist.
    """
    try:
        if pca_features.shape[0] < n_clusters:
            raise ClassificationError(
                "Not enough valid pixels to form the requested number of "
                "clusters. Try reducing the cluster count."
            )
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pca_features)
        return labels
    except ClassificationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ClassificationError(f"KMeans clustering failed: {exc}") from exc


def interpret_clusters(
    labels: np.ndarray,
    ndvi_valid: np.ndarray,
    ndwi_valid: np.ndarray,
    ndbi_valid: np.ndarray,
    n_clusters: int,
) -> Dict[int, str]:
    """Automatically interpret cluster IDs into semantic LULC classes.

    Logic:
        1. The cluster with the highest mean NDWI -> Water.
        2. Among remaining clusters, the one with highest mean NDVI ->
           Dense Vegetation.
        3. Among remaining clusters, the one with highest mean NDBI ->
           Built-up.
        4. Remaining clusters are ranked by NDVI (descending) and assigned
           to Sparse Vegetation, Mixed Built-up, Bare/Open Land in that
           order of decreasing "greenness" / increasing "bareness".

    Args:
        labels: Cluster label per valid pixel.
        ndvi_valid: NDVI values for valid pixels.
        ndwi_valid: NDWI values for valid pixels.
        ndbi_valid: NDBI values for valid pixels.
        n_clusters: Total number of clusters.

    Returns:
        Dictionary mapping raw cluster label -> LULC class name.
    """
    cluster_stats = []
    for cluster_id in range(n_clusters):
        mask = labels == cluster_id
        if not np.any(mask):
            continue
        cluster_stats.append(
            {
                "cluster_id": cluster_id,
                "mean_ndvi": float(np.mean(ndvi_valid[mask])),
                "mean_ndwi": float(np.mean(ndwi_valid[mask])),
                "mean_ndbi": float(np.mean(ndbi_valid[mask])),
            }
        )

    remaining = {stat["cluster_id"] for stat in cluster_stats}
    assignment: Dict[int, str] = {}

    # 1. Water = highest NDWI
    water_stat = max((s for s in cluster_stats if s["cluster_id"] in remaining),
                      key=lambda s: s["mean_ndwi"])
    assignment[water_stat["cluster_id"]] = "Water"
    remaining.discard(water_stat["cluster_id"])

    # 2. Dense Vegetation = highest NDVI (among remaining)
    if remaining:
        veg_stat = max((s for s in cluster_stats if s["cluster_id"] in remaining),
                        key=lambda s: s["mean_ndvi"])
        assignment[veg_stat["cluster_id"]] = "Dense Vegetation"
        remaining.discard(veg_stat["cluster_id"])

    # 3. Built-up = highest NDBI (among remaining)
    if remaining:
        built_stat = max((s for s in cluster_stats if s["cluster_id"] in remaining),
                          key=lambda s: s["mean_ndbi"])
        assignment[built_stat["cluster_id"]] = "Built-up"
        remaining.discard(built_stat["cluster_id"])

    # 4. Remaining clusters ranked by NDVI descending ->
    #    Sparse Vegetation, Mixed Built-up, Bare/Open Land
    remaining_stats = sorted(
        (s for s in cluster_stats if s["cluster_id"] in remaining),
        key=lambda s: s["mean_ndvi"],
        reverse=True,
    )
    fallback_labels = ["Sparse Vegetation", "Mixed Built-up", "Bare/Open Land"]
    for idx, stat in enumerate(remaining_stats):
        label = fallback_labels[idx] if idx < len(fallback_labels) else "Bare/Open Land"
        assignment[stat["cluster_id"]] = label

    return assignment


def build_lulc_raster(
    labels: np.ndarray,
    cluster_to_class: Dict[int, str],
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Construct the final uint8 classified LULC raster.

    Args:
        labels: 1D cluster labels for valid pixels.
        cluster_to_class: Mapping from cluster id to class name.
        valid_mask: 2D boolean mask of valid pixels (rows, cols).

    Returns:
        2D uint8 array of LULC class IDs, matching the raster shape.
    """
    rows, cols = valid_mask.shape
    lulc = np.zeros((rows, cols), dtype=np.uint8)  # default 0 = NoData

    class_id_per_label = np.array(
        [CLASS_IDS[cluster_to_class[c]] for c in range(len(cluster_to_class))],
        dtype=np.uint8,
    ) if cluster_to_class else np.array([], dtype=np.uint8)

    # Map each label (only valid entries) back into 2D space
    flat_lulc = np.zeros(rows * cols, dtype=np.uint8)
    valid_flat_idx = np.flatnonzero(valid_mask.ravel())
    mapped_values = np.array(
        [CLASS_IDS[cluster_to_class[label]] for label in labels], dtype=np.uint8
    )
    flat_lulc[valid_flat_idx] = mapped_values
    lulc = flat_lulc.reshape(rows, cols)
    return lulc


def stretch_percentile(band: np.ndarray, lower: float = 2, upper: float = 98) -> np.ndarray:
    """Apply a percentile-based contrast stretch to a single band.

    Args:
        band: 2D array of raw reflectance values.
        lower: Lower percentile cutoff.
        upper: Upper percentile cutoff.

    Returns:
        2D float array stretched to the [0, 1] range.
    """
    finite_vals = band[np.isfinite(band)]
    if finite_vals.size == 0:
        return np.zeros_like(band, dtype=np.float32)

    p_low, p_high = np.percentile(finite_vals, [lower, upper])
    if p_high <= p_low:
        p_high = p_low + EPSILON

    stretched = (band - p_low) / (p_high - p_low)
    stretched = np.clip(stretched, 0, 1)
    return stretched.astype(np.float32)


def build_rgb_composite(array: np.ndarray) -> np.ndarray:
    """Build a percentile-stretched true-color RGB composite (B4, B3, B2).

    Args:
        array: Raw Sentinel-2 raster array (12, rows, cols).

    Returns:
        3D array (rows, cols, 3) of stretched RGB values in [0, 1].
    """
    red = array[BAND_INDEX["B4"]].astype(np.float32)
    green = array[BAND_INDEX["B3"]].astype(np.float32)
    blue = array[BAND_INDEX["B2"]].astype(np.float32)

    r_stretched = stretch_percentile(red)
    g_stretched = stretch_percentile(green)
    b_stretched = stretch_percentile(blue)

    rgb = np.dstack([r_stretched, g_stretched, b_stretched])
    return rgb


def calculate_area_statistics(
    lulc: np.ndarray, pixel_width: float, pixel_height: float
) -> pd.DataFrame:
    """Calculate per-class pixel count, area, and percentage statistics.

    Args:
        lulc: 2D uint8 classified raster.
        pixel_width: Pixel width in map units (metres).
        pixel_height: Pixel height in map units (metres).

    Returns:
        Pandas DataFrame with columns: Class, Pixel Count, Area (m2),
        Area (ha), Percentage.
    """
    pixel_area_m2 = abs(pixel_width) * abs(pixel_height)
    total_valid_pixels = np.sum(lulc != CLASS_IDS["NoData"])

    records = []
    for class_name, class_id in CLASS_IDS.items():
        if class_name == "NoData":
            continue
        count = int(np.sum(lulc == class_id))
        area_m2 = count * pixel_area_m2
        area_ha = area_m2 / 10_000.0
        pct = (count / total_valid_pixels * 100.0) if total_valid_pixels > 0 else 0.0
        records.append(
            {
                "Class": class_name,
                "Pixel Count": count,
                "Area (m2)": round(area_m2, 2),
                "Area (ha)": round(area_ha, 4),
                "Percentage": round(pct, 2),
            }
        )

    df = pd.DataFrame(records)
    df = df.sort_values("Pixel Count", ascending=False).reset_index(drop=True)
    return df


def export_classified_geotiff(
    lulc: np.ndarray, profile: dict
) -> bytes:
    """Export the classified raster as a compressed GeoTIFF (in-memory).

    Args:
        lulc: 2D uint8 classified raster.
        profile: Original rasterio profile (CRS, transform, etc.).

    Returns:
        Raw bytes of the exported GeoTIFF file.
    """
    out_profile = profile.copy()
    for key in ("_nodata", "_bounds", "_res"):
        out_profile.pop(key, None)

    out_profile.update(
        {
            "driver": "GTiff",
            "dtype": "uint8",
            "count": 1,
            "compress": "lzw",
            "nodata": 0,
        }
    )

    with MemoryFile() as memfile:
        with memfile.open(**out_profile) as dataset:
            dataset.write(lulc, 1)
        return memfile.read()


def figure_to_png_bytes(fig: plt.Figure) -> bytes:
    """Convert a matplotlib figure to PNG bytes.

    Args:
        fig: The matplotlib figure to export.

    Returns:
        Raw PNG bytes.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def format_file_size(num_bytes: int) -> str:
    """Format a byte count into a human-readable string.

    Args:
        num_bytes: Size in bytes.

    Returns:
        Human-readable size string, e.g. "12.34 MB".
    """
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def render_sidebar() -> int:
    """Render the sidebar with project info, workflow, and controls.

    Returns:
        The number of clusters selected by the user.
    """
    st.sidebar.title("🛰 Project Information")
    st.sidebar.markdown(
        """
        This application performs **unsupervised Land Use / Land Cover
        (LULC) classification** on a 12-band Sentinel-2 Surface Reflectance
        composite exported from Google Earth Engine.

        It combines spectral indices, dimensionality reduction (PCA), and
        KMeans clustering, then automatically interprets each cluster into
        a meaningful LULC class using NDVI / NDWI / NDBI statistics.
        """
    )

    st.sidebar.title("⚙️ Workflow")
    st.sidebar.markdown(
        """
        1. Upload a 12-band Sentinel-2 GeoTIFF
        2. Validate raster structure
        3. Extract bands & compute NDVI / NDWI / NDBI
        4. Build a 15-feature stack
        5. Mask invalid pixels
        6. Standardize features
        7. Reduce dimensionality with PCA (95% variance)
        8. Cluster with KMeans
        9. Auto-interpret clusters into LULC classes
        10. Visualize, compute area stats, and export results
        """
    )

    st.sidebar.title("🔢 Clustering Settings")
    n_clusters = st.sidebar.slider(
        "Number of clusters", min_value=4, max_value=10, value=6, step=1
    )

    st.sidebar.title("📉 PCA Settings")
    st.sidebar.markdown("**Variance retained:** 95% (fixed, `n_components=0.95`)")

    return n_clusters


def render_raster_info(profile: dict, dtype_str: str, file_size_bytes: int) -> None:
    """Display raster metadata in the main page.

    Args:
        profile: Rasterio profile dictionary (with extra `_nodata`, `_res` keys).
        dtype_str: Data type string of the raster.
        file_size_bytes: Size of the uploaded file in bytes.
    """
    st.subheader("📄 Raster Information")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Number of Bands", profile["count"])
    col2.metric("Width (px)", profile["width"])
    col3.metric("Height (px)", profile["height"])
    col4.metric("Datatype", dtype_str)

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("CRS", str(profile["crs"]))
    res = profile.get("_res", (None, None))
    res_str = f"{res[0]:.2f} x {res[1]:.2f}" if res[0] is not None else "N/A"
    col6.metric("Resolution (units)", res_str)
    nodata = profile.get("_nodata")
    col7.metric("NoData Value", str(nodata) if nodata is not None else "None")
    col8.metric("File Size", format_file_size(file_size_bytes))


def render_legend(ax: plt.Axes) -> None:
    """Attach a legend patch list to a matplotlib axis for the LULC map.

    Args:
        ax: The matplotlib axis on which to draw the legend.
    """
    patches = [
        mpatches.Patch(color=CLASS_COLORS[name], label=name)
        for name in CLASS_IDS
        if name != "NoData"
    ]
    ax.legend(
        handles=patches,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=3,
        frameon=False,
        fontsize=9,
    )


def run_pipeline(
    file_bytes: bytes, file_size_bytes: int, n_clusters: int, progress_bar, status_text
) -> None:
    """Execute the full LULC classification pipeline and render results.

    Args:
        file_bytes: Raw bytes of the uploaded GeoTIFF.
        file_size_bytes: Size of the file in bytes (for display).
        n_clusters: Number of KMeans clusters to use.
        progress_bar: Streamlit progress bar widget.
        status_text: Streamlit empty() placeholder for status text.
    """
    total_steps = len(PROGRESS_STEPS)

    def update_progress(step_idx: int) -> None:
        progress_bar.progress((step_idx + 1) / total_steps)
        status_text.info(f"⏳ {PROGRESS_STEPS[step_idx]}...")

    try:
        # Step 1: Reading raster
        update_progress(0)
        array, profile, dtype_str = read_raster(file_bytes)

        # Step 2: Validating image
        update_progress(1)
        validate_raster(array)
        render_raster_info(profile, dtype_str, file_size_bytes)

        # Step 3: Extracting bands
        update_progress(2)
        key_bands = extract_bands(array)

        # Step 4: Calculating NDVI
        update_progress(3)
        ndvi = calculate_ndvi(key_bands["nir"], key_bands["red"])

        # Step 5: Calculating NDWI
        update_progress(4)
        ndwi = calculate_ndwi(key_bands["green"], key_bands["nir"])

        # Step 6: Calculating NDBI
        update_progress(5)
        ndbi = calculate_ndbi(key_bands["swir1"], key_bands["nir"])

        # Step 7: Building feature stack
        update_progress(6)
        feature_stack = build_feature_stack(array, ndvi, ndwi, ndbi)

        # Step 8: Removing invalid pixels
        update_progress(7)
        nodata_value = profile.get("_nodata")
        valid_mask = build_valid_mask(feature_stack, nodata_value)

        if not np.any(valid_mask):
            raise ClassificationError(
                "No valid pixels remain after masking NaN / Inf / NoData / "
                "zero-value pixels. Please check the input raster."
            )

        n_features, rows, cols = feature_stack.shape
        feature_matrix_full = feature_stack.reshape(n_features, -1).T  # (rows*cols, features)
        valid_flat_mask = valid_mask.ravel()
        feature_matrix = feature_matrix_full[valid_flat_mask]

        ndvi_valid = ndvi.ravel()[valid_flat_mask]
        ndwi_valid = ndwi.ravel()[valid_flat_mask]
        ndbi_valid = ndbi.ravel()[valid_flat_mask]

        # Step 9: Scaling
        update_progress(8)
        scaled_features, _scaler = scale_features(feature_matrix)

        # Step 10: Running PCA
        update_progress(9)
        pca_features, pca_model = apply_pca(scaled_features)

        st.subheader("📊 Dimensionality Reduction (PCA)")
        pca_col1, pca_col2 = st.columns(2)
        pca_col1.metric("Retained Components", pca_model.n_components_)
        pca_col2.metric(
            "Cumulative Explained Variance",
            f"{np.sum(pca_model.explained_variance_ratio_) * 100:.2f}%",
        )

        # Step 11: Running KMeans
        update_progress(10)
        labels = run_kmeans(pca_features, n_clusters)

        # Step 12: Interpreting clusters
        update_progress(11)
        cluster_to_class = interpret_clusters(
            labels, ndvi_valid, ndwi_valid, ndbi_valid, n_clusters
        )

        # Step 13: Generating LULC raster
        update_progress(12)
        lulc = build_lulc_raster(labels, cluster_to_class, valid_mask)

        # Step 14: Rendering map
        update_progress(13)
        rgb = build_rgb_composite(array)

        ordered_classes = [name for name in CLASS_IDS]
        colors = [CLASS_COLORS[name] for name in ordered_classes]
        cmap = ListedColormap(colors)

        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        axes[0].imshow(rgb)
        axes[0].set_title("Original RGB (2–98% Stretch)")
        axes[0].axis("off")

        axes[1].imshow(lulc, cmap=cmap, vmin=0, vmax=len(ordered_classes) - 1)
        axes[1].set_title("LULC Classification")
        axes[1].axis("off")
        render_legend(axes[1])

        st.subheader("🗺️ Classification Results")
        st.pyplot(fig)

        # Step 15: Exporting GeoTIFF
        update_progress(14)
        geotiff_bytes = export_classified_geotiff(lulc, profile)
        png_bytes = figure_to_png_bytes(fig)

        # Step 16: Finished
        update_progress(15)
        status_text.success("✅ Classification complete!")

        # Area statistics
        st.subheader("📈 Area Statistics")
        res = profile.get("_res", (1.0, 1.0))
        stats_df = calculate_area_statistics(lulc, res[0], res[1])
        st.dataframe(stats_df, use_container_width=True)

        # Cluster interpretation table
        st.subheader("🔍 Cluster Interpretation")
        interp_df = pd.DataFrame(
            [{"Cluster ID": cid, "Assigned Class": cname}
             for cid, cname in sorted(cluster_to_class.items())]
        )
        st.dataframe(interp_df, use_container_width=True)

        # Downloads
        st.subheader("⬇️ Downloads")
        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="Download Classified GeoTIFF",
                data=geotiff_bytes,
                file_name="lulc_classified.tif",
                mime="image/tiff",
            )
        with dl_col2:
            st.download_button(
                label="Download PNG Map",
                data=png_bytes,
                file_name="lulc_classified.png",
                mime="image/png",
            )

        plt.close(fig)

    except RasterValidationError as exc:
        status_text.empty()
        st.error(f"🚫 Raster validation error: {exc}")
    except ClassificationError as exc:
        status_text.empty()
        st.error(f"🚫 Classification error: {exc}")
    except MemoryError:
        status_text.empty()
        st.error(
            "🚫 The image is too large to process with available memory. "
            "Please try a smaller raster or crop the area of interest."
        )
    except Exception as exc:  # noqa: BLE001 - final safety net
        status_text.empty()
        st.error(f"🚫 An unexpected error occurred: {exc}")


def main() -> None:
    """Main Streamlit application entry point."""
    st.set_page_config(
        page_title="Automatic Sentinel-2 LULC Classification",
        page_icon="🛰",
        layout="wide",
    )

    st.title("🛰 Automatic Sentinel-2 LULC Classification")
    st.markdown(
        "Upload a **12-band Sentinel-2 Surface Reflectance** GeoTIFF "
        "(exported from Google Earth Engine) to automatically generate a "
        "Land Use / Land Cover classification map."
    )

    n_clusters = render_sidebar()

    uploaded_file = st.file_uploader(
        "Upload GeoTIFF", type=["tif", "tiff"], accept_multiple_files=False
    )

    if uploaded_file is None:
        st.info("👆 Please upload a Sentinel-2 GeoTIFF file to begin.")
        return

    file_bytes = uploaded_file.getvalue()
    file_size_bytes = len(file_bytes)

    if file_size_bytes == 0:
        st.error("🚫 The uploaded file is empty. Please upload a valid GeoTIFF.")
        return

    generate = st.button("Generate LULC Map", type="primary")

    if generate:
        progress_bar = st.progress(0)
        status_text = st.empty()
        run_pipeline(file_bytes, file_size_bytes, n_clusters, progress_bar, status_text)


if __name__ == "__main__":
    main()