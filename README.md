# Forest fragmentation analysis pipelines

This repository contains a set of raster-based workflows for simulating forest loss and quantifying landscape fragmentation. The codebase supports multiple implementations of the same general analysis pipeline:

1. generate a random or thresholded deforestation raster,
2. convert it to a binary forest/non-forest map,
3. identify contiguous forest patches (clumps), and
4. summarize patch size and fragmentation metrics.

The repository is organized around three main processing styles:

- a modern GPU-accelerated global pipeline,
- a GRASS GIS workflow for multi-core country-level analysis, and
- a QGIS-based workflow for single-core, desktop-friendly runs.

## Project overview

The workflows in this repository are designed for spatial ecology and landscape fragmentation research. They are especially useful for studying how forest patches respond to random or structured deforestation scenarios across different spatial scales.

The main goal is to produce patch-level statistics such as:

- number of fragments,
- patch size distribution,
- area-based fragmentation summaries,
- outputs suitable for downstream analysis and visualization.

## Recommended pipeline

The latest and most capable implementation is under [src/hansen](src/hansen). This is the latest workflow and is intended as the primary public-facing implementation for large-scale analysis.

It is a GPU-accelerated, hardware-agnostic global pipeline built around CuPy and CuCIM for high-performance raster processing. It uses custom CUDA kernels to make the workflow portable across CUDA-capable GPU hardware while remaining embarrassingly parallel at the tile and window level. A key feature of this workflow is the use of a Depth-First Search (DFS) approach for checking window-level spanning clusters, which is implemented directly in custom GPU kernels for efficient raster analysis.

## Repository structure

- [src/hansen](src/hansen) — latest workflow; GPU-accelerated, hardware-agnostic global pipeline for large-scale fragmentation analysis.
- [src/grass_scripts](src/grass_scripts) — GRASS-based pipeline for multi-core, parallelized country-level analysis.
- [src/qgis_scripts](src/qgis_scripts) — QGIS-based single-core pipeline for reproducible GIS processing workflows.
- [src/30m_pipeline/fragA_global](src/30m_pipeline/fragA_global) — GPU-accelerated global pipeline for the 30 m resolution workflow.
- [src/30m_pipeline/fragA](src/30m_pipeline/fragA) — earlier CPU/NumPy-oriented fragmentation workflow.
- [docs](docs) — supporting workflow documentation and presentation assets.
- [src/analyse](src/analyse) — analysis and visualization helpers.

## Pipeline summaries

### 1. Hansen GPU workflow

The [src/hansen](src/hansen) code provides the most recent implementation and is the recommended entry point for new work. It uses custom CUDA kernels to process raster tiles efficiently and is intended for global or very large-scale fragmentation analyses. In particular, it uses a Depth-First Search (DFS) strategy to check whether forest clusters span window boundaries at the window level, enabling efficient connected-component-style analysis over large tiled rasters.

Typical components include:

- raster tile loading,
- binary forest/non-forest classification,
- connected-component and clump detection,
- patch statistics generation,
- output export for downstream analysis.

### 2. GRASS multi-core pipeline

The GRASS workflow in [src/grass_scripts](src/grass_scripts) is optimized for country-level analysis and is explicitly designed to run in a multi-core, parallelized manner. It uses GRASS GIS commands such as raster calculations, neighborhood operations, clumping, and zonal statistics.

This is a good fit when you want:

- country-scale or regional processing,
- repeated runs over many parameter settings,
- GRASS-native raster workflows.

### 3. QGIS single-core pipeline

The QGIS workflow in [src/qgis_scripts](src/qgis_scripts) provides a single-core processing pipeline that runs through QGIS and QGIS Processing tools. It is more desktop-oriented and easier to inspect step by step, but it is not intended for the same scale or throughput as the GPU workflow.

This is a useful reference implementation when you want:

- a transparent QGIS-based processing chain,
- reproducible GIS operations,
- a simpler environment for testing and debugging.

### 4. Global 30 m pipeline

The [src/30m_pipeline/fragA_global](src/30m_pipeline/fragA_global) directory contains the global 30 m resolution implementation of the GPU-accelerated fragmentation workflow. It is the global-scale counterpart to the earlier 30 m local workflow and is intended for larger experiments and broader spatial coverage. This implementation uses a GPU-accelerated Hoshen-Kopelman (HK) algorithm for connected-component labeling and related fragmentation analysis, and it also relies on custom CUDA kernels to keep the computation hardware agnostic and embarrassingly parallel.

## Typical workflow

A typical run follows this pattern:

1. prepare an input raster or synthetic random raster,
2. define a deforestation threshold,
3. convert the raster into a binary forest/non-forest representation,
4. identify connected forest patches,
5. calculate patch metrics and export summary outputs.

## Dependencies

The exact dependencies vary by workflow, but the main ones are:

- Python 3
- NumPy
- rasterio
- CuPy and CuCIM for the GPU workflow
- GRASS GIS for the GRASS pipeline
- QGIS and QGIS Processing for the QGIS pipeline

## Notes for reuse and publication

This repository is intended to be shared and reused for reproducible spatial analysis. The code is organized by processing approach so that each workflow can be inspected, compared, and extended independently.

If you are publishing or presenting this work, the most important framing is:

- [src/hansen](src/hansen) is the latest and recommended GPU-accelerated, hardware-agnostic global pipeline, using custom CUDA kernels and a Depth-First Search (DFS) approach for window-level spanning-cluster checks.
- [src/grass_scripts](src/grass_scripts) is the multi-core parallelized pipeline for country-level analysis.
- [src/qgis_scripts](src/qgis_scripts) is the single-core QGIS pipeline.
- [src/30m_pipeline/fragA_global](src/30m_pipeline/fragA_global) is the GPU-accelerated global pipeline, using a GPU-accelerated Hoshen-Kopelman (HK) algorithm with custom CUDA kernels for hardware-agnostic, embarrassingly parallel processing.
