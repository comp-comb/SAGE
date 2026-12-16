# SAGE (Soot Aggregate Geometry Extraction)

SAGE is a framework for automated segmentation and morphological analysis of soot aggregates in high-resolution transmission electron microscopy (HRTEM/TEM) images. Built upon [Matterport's Mask R-CNN implementation](https://github.com/matterport/Mask_RCNN), SAGE uses machine learning to identify and segment primary particle boundaries within soot aggregates, providing the basis for subsequent morphological extraction and quantitative analysis. The framework is intended to reduce the time and effort associated with manual image segmentation while enabling more efficient characterization of soot aggregate structures. 

SAGE models are developed through a sequential training approach that utilizes transfer learning, beginning with an initial model trained on a large collection of synthetically generated TEM images, followed by fine-tuning using a smaller number of manually segmented experimental TEM images. 

![Placeholder Example of SAGE primary-particle segmentation](docs/images/sage_segmentation_example.png)

### Citing this repository

Please cite the corresponding paper for any work related to using SAGE models for primary particle segmentation or building upon this workflow:
> [Day, T.P., Mukut, K.M., Klacik, L., O'Donnel, R., Wasilewski, J., & Roy, S.P. (2025). SAGE: A machine learning model for primary particle segmentation in TEM images of soot aggregates. Proceedings of the Combustion Institute, 41, 105821.][sage]



[sage]: https://doi.org/10.1016/j.proci.2025.105821

## Features

1. **Model Training (`SAGE_train.ipynb`)**
    - Train new SAGE models using the provided training pipeline.
    - Fine-tune existing SAGE models with additional images.

2. **Model Inference and Analysis (`SAGE_ANALYZE.ipynb`)**
    - Apply pretrained or new models to TEM images for primary-particle segmentation.
    - Visualize and save predicted segmentation masks.
    - Compare segmentation results and model performance using quantitative metrics.
    - Extract morphological properties, including primary particle diameter, radius of gyration, and fractal dimension.

3. **Morphological Data Analysis (`SAGE_POSTPROCESS.ipynb`)**
    - Analyze extracted morphological properties
    - Generate particle size distributions and aggregate statistics
    - Compare ground-truth metrics with those extracted from model predictions.

    
## Pretrained Models: 
Multiple pretrained models are available for use in analysis, segmentation, or comparison. These models are available through SAGE releases or can be downloaded directly through the provided notebooks.

**Original Models** 
- **SAGE<sub>0</sub>**: Initial model trained on synthetically generated TEM images of soot aggregates.
- **SAGE<sub>1</sub>**: SAGE<sub>0</sub> fine-tuned using a set of manually segmented experimental TEM images.
- **SAGE<sub>2</sub>**: SAGE<sub>1</sub> further fine-tuned using the same TEM images with a second set of manual segmentations produced by different analysts. This was done to investigate whether incorporating different segmentation interpretations could improve model generalization.

- **COCO<sub>1</sub>**: Model trained with same images and annotations as SAGE<sub>1</sub>, but initialized with COCO pretrained weights rather than SAGE<sub>0</sub> pretrained weights.
- **COCO<sub>2</sub>**: Model trained with same images and annotations as SAGE<sub>2</sub>, initialized with COCO<sub>1</sub> weights. Together, the COCO-based models provide a comparison for evaluating the effect of synthetic-image pretraining before fine-tuning on manually segmented TEM images.

**Improved Models** -These models extend the SAGE<sub>1</sub> training approach using additional manually segmented images.
- **SAGE<sub>1-exp</sub>**: Extended version of SAGE<sub>1</sub>, incorporating additional manually segmented TEM images from multiple sources and imaging scales.
- **SAGE<sub>1-exp-N</sub>**: Scale-normalized version of SAGE<sub>1-exp</sub>, trained using the same images after normalizing their imaging scales to a common resolution.


## Datasets

Several datasets containing synthetically generated and experimentally acquired TEM images are available for download through the repository's GitHub Releases. When running `SAGE_train` or `SAGE_ANALYZE`, the required datasets are automatically downloaded and organized into the data directory. These include datasets used for model training and validation, as well as model evaluation and morphology extraction. 

A separate [TEM Image Registry](https://github.com/timday23/TEM_image_registry) is under development to provide a centralized repository for TEM images, segmentation annotations, and necessary metadata. The registry will also facilitate dataset curation by allowing users to create datasets from the available images and annotations, or download preexisting collections for use.

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/comp-comb/SAGE.git
```
### 2. Install [Micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) (Recommended) or [Conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html)

### 3. Change to repository folder

```bash
cd SAGE
```

### 4. Create a virtual environment from requirements.yml
**Micromamba**
```bash
micromamba env create -f requirements.yml -y
```
**Conda**
```bash
conda env create -f requirements.yml
```

### 4. Activate virtual environment
**Micromamba**
```bash
micromamba activate SAGE-env
```
**Conda**
```bash
conda activate SAGE-env
```

### 5. Open Jupyter notebook to access files and notebooks:
Once your virtual environment is activated, launch Jupyter Notebook to view and run the notebooks included in this repository. 

**Launch Jupyter Notebook**
```bash
jupyter notebook
```
Copy and paste one of the links into your browser, showing the folder contents of the repository. Usage on remote machines may require some port forwarding. 


## Hardware information
The developed models were trained and tested using Nvidia Tesla K-80 GPUs.

**Later TensorFlow versions (TF 2.11+) loses support for Tesla K-80 GPUs. For newer GPUs, a compatible version of CUDA, cuDNN, and TensorFlow is recommended, and should work with minimal adjustments to existing the codebase.**






### Acknowledgements
This research was partially funded by the Wisconsin Space Grant Consortium (WSGC) through the Dr. Laurel Salton Clark Graduate and Professional Award. The authors acknowledge support from the National Science Foundation, United States, as some of this material is based upon work supported by the National Science Foundation, Unites States under Grant No. 2144290.
