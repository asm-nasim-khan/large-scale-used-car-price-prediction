# Large-Scale Used Car Price Prediction

A memory-efficient machine learning study of vehicle price prediction using approximately **3 million US vehicle listings**. This project investigates how large-scale data processing, feature engineering, dimensionality reduction, and ensemble learning affect predictive performance and computational efficiency in a resource-constrained environment.

**Author:** A S M Nasim Khan  
**Academic context:** EECS 835, The University of Kansas | Fall 2026

## Project highlights

- Processed 3,000,040 original records using chunk-based data processing rather than loading the complete feature table into memory.
- Reduced the cleaned CSV storage footprint by **67.14%** using Apache Parquet with Snappy compression.
- Reduced cumulative batch memory usage by **39.59%** through feature selection and data type optimization.
- Engineered and standardized 257 predictors, then reduced them to 178 principal components while retaining **95.02%** of training variance.
- Trained six individual model configurations and evaluated three prediction-averaging ensembles on 599,999 held-out records.
- Achieved an **R² of 0.8894**, MAE of **$2,769.61**, and RMSE of **$6,393.21** with LightGBM without PCA.

## Dataset

The project uses the [US Used Cars Dataset](https://www.kaggle.com/datasets/ananaymital/us-used-cars-dataset) from Kaggle, downloaded using `kagglehub`.

| Property | Value |
|---|---:|
| Original records | 3,000,040 |
| Original columns | 66 |
| Records after duplicate removal | 3,000,000 |
| Final records after abnormal-value treatment | 2,999,997 |
| Training records | 2,399,998 |
| Testing records | 599,999 |
| Target | Vehicle listing price (USD) |
| Train/test split | 80/20 |
| Random seed | 42 |

The dataset includes vehicle specifications, mileage, model year, manufacturer, vehicle history, fuel economy, dealership information, and listing characteristics. It includes both new and used vehicle listings. The original dataset and generated Parquet datasets are not distributed with this repository; obtain the source data from Kaggle and observe its applicable usage terms.

## Methodology

```mermaid
flowchart TD
    A[Raw CSV and initial inspection] --> B[Chunk-based cleaning and duplicate removal]
    B --> C[Parquet conversion and memory optimization]
    C --> D[Abnormal-value treatment and EDA]
    D --> E[Feature selection and redundancy removal]
    E --> F[Train-test split and missing-value treatment]
    F --> G[Feature engineering and categorical encoding]
    G --> H[Log transformations and standardization]
    H --> I[257 standardized predictors]
    I --> J[178 PCA components]
    I --> K[Linear Regression, Ridge, LightGBM]
    J --> L[Linear Regression, Ridge, LightGBM]
    K --> M[Ensemble A]
    L --> N[Ensemble B]
    K --> O[Hybrid Ensemble C]
    L --> O
    K --> P[Performance comparison]
    L --> P
    M --> P
    N --> P
    O --> P
```
![Experimental Framework and Ensemble Architecture](Model_Training/ensemble_architecture.webp)

### 1. Large-scale data cleaning and storage optimization

The initial inspection identified missing values, duplicate listing identifiers, and structural differences in missingness between new and used vehicles. The cleaning pipeline read the CSV in batches of 100,000 rows, tracked confirmed duplicate listing identifiers across batches, removed four entirely empty columns, and appended cleaned batches directly to disk. Forty duplicate records were removed.

The cleaned CSV was converted to Parquet with Snappy compression. Subsequent processing used column selection, data type optimization, batch-wise transformations, and explicit release of temporary objects. Power and torque strings were parsed into numerical values and RPM fields.

| Optimization | Before | After | Reduction |
|---|---:|---:|---:|
| Cleaned CSV to Parquet | 9.28 GB | 3.05 GB | 67.14% |
| Cumulative batch memory | 16.10 GB | 9.73 GB | 39.59% |
| Parquet optimization | 3.05 GB | 2.90 GB | Approx. 4.9% |

Memory figures represent cumulative batch memory estimates, not peak process RAM. Initial exploratory sampling was used for inspection; final model training used the complete training split.

### 2. Abnormal-value treatment and exploratory data analysis

Implausible mileage and front-legroom values were marked missing rather than removing entire records. Three suspicious multi-million-dollar price records were removed, retaining 99.9999% of the deduplicated dataset.

EDA covered numerical distributions, skewness, categorical cardinality, frequency distributions, missingness, Pearson correlation, and categorical redundancy. The analysis included 24 numerical variables (including the target) and 28 categorical variables. High-cardinality fields required alternatives to unrestricted one-hot encoding.

Horsepower and mileage were among the strongest numerical correlates of price. Strong relationships between vehicle dimensions, power measurements, and fuel economy motivated the subsequent PCA experiment.

### 3. Feature selection and preprocessing

Redundant categorical representations (`engine_type`, `wheel_system_display`, and `transmission`) were removed, while correlated numerical predictors were retained for the PCA comparison. The feature-selected dataset contained 54 columns including the target.

The dataset was split before fitting imputation, encoding, scaling, and PCA parameters. Numerical missing values were imputed using training medians; categorical missing values received explicit representations, and Boolean features preserved an unknown state.

Feature engineering included vehicle age, mileage per year, average fuel economy, listing date attributes, description length, option counts, and missingness indicators. Selected categorical variables were one-hot encoded with rare-category handling; high-cardinality fields were frequency encoded using training counts. Raw text and redundant representations were removed after extracting useful attributes.

The resulting 268 predictors underwent training-based skewness analysis, 16 log transformations, and removal of 11 zero-variance features. StandardScaler parameters were fitted only on the training split and applied to both splits. The target price was not transformed.

### 4. Principal component analysis (PCA)

PCA was fitted using the covariance matrix of the complete standardized training dataset, accumulated in batches, followed by eigendecomposition. The test dataset was transformed using the training-derived parameters.

| Metric | Value |
|---|---:|
| Original standardized predictors | 257 |
| Retained principal components | 178 |
| Explained variance retained | 95.0241% |
| Dimensionality reduction | 30.7393% |
| Standardized dataset size | 165.79 MB |
| PCA dataset size | 3,017.27 MB |

Despite reducing dimensionality, PCA increased disk usage approximately 18.2-fold because dense component values were less compressible than the original standardized features. Explained variance is not equivalent to predictive importance.

### 5. Model training and ensemble learning

Three regression algorithms were trained independently on standardized features and PCA components:

- **Linear Regression:** ordinary least squares using batch-wise QR decomposition.
- **Ridge Regression:** L2-regularized regression with alpha = 1, using the same memory-efficient QR approach.
- **LightGBM:** gradient-boosted decision trees with 200 boosting rounds, learning rate 0.1, 31 leaves, maximum bin count 63, and two processing threads.

Batch-wise QR decomposition avoided loading the complete dense training matrix for linear and ridge regression. LightGBM used a preallocated float32 training matrix, bounded histogram memory, and batch-wise test prediction.

Three equal-weight ensembles were constructed from the saved predictions:

| Ensemble | Composition |
|---|---|
| A | Average of the three models without PCA |
| B | Average of the three models with PCA |
| C | Average of all six individual models |

No ensemble weights were optimized on the test set. The ensembles were evaluated as experimental alternatives, not assumed to improve performance.

## Experimental results

All configurations were evaluated using the same held-out test split. MAE and RMSE are in USD; R² is unitless. Results are ranked by RMSE.

| Rank | Model | Input | MAE ($) | RMSE ($) | R² |
|---:|---|---|---:|---:|---:|
| 1 | **LightGBM** | **Without PCA** | **2,769.61** | **6,393.21** | **0.8894** |
| 2 | LightGBM | With PCA | 3,782.08 | 8,074.27 | 0.8235 |
| 3 | Ensemble A | Without PCA | 4,011.75 | 8,154.64 | 0.8200 |
| 4 | Ensemble C | Hybrid | 4,204.16 | 8,560.66 | 0.8016 |
| 5 | Ensemble B | With PCA | 4,692.61 | 9,251.07 | 0.7684 |
| 6 | Ridge Regression | Without PCA | 5,085.30 | 9,819.83 | 0.7390 |
| 7 | Linear Regression | Without PCA | 5,085.40 | 9,819.84 | 0.7390 |
| 8 | Linear Regression | With PCA | 5,588.90 | 10,518.70 | 0.7005 |
| 9 | Ridge Regression | With PCA | 5,588.90 | 10,518.70 | 0.7005 |

### Computational performance

| Model | Training without PCA (s) | Training with PCA (s) | Prediction without PCA (s) | Prediction with PCA (s) |
|---|---:|---:|---:|---:|
| Linear Regression | 126.35 | 132.69 | 0.42 | 0.31 |
| Ridge Regression | 126.35 | 132.68 | 0.46 | 0.36 |
| LightGBM | 250.87 | 460.36 | 10.19 | 8.58 |

Linear and ridge training times include a shared QR computation and should not be added together as independent costs. Prediction timings measure model prediction rather than total file-reading and preprocessing time. Timings are specific to the experimental Colab environment.

### Key findings

- LightGBM without PCA achieved the best performance across all nine configurations.
- PCA reduced the number of predictors but increased LightGBM RMSE by approximately 26.3% and training time by approximately 83.5%.
- Equal-weight ensembles improved upon the individual linear and ridge models but did not outperform LightGBM. Averaging weaker predictions with a stronger model can reduce overall performance.
- Horsepower, mileage, model-name frequency, year, and vehicle age were the five leading predictors by LightGBM gain importance without PCA. Gain importance describes model usage, not causal effects.
- Dimensionality reduction, storage efficiency, and predictive accuracy are distinct objectives and should be evaluated separately.

## Repository structure

```text
.
├── README.md
├── used_car_price_prediction.ipynb
├── EDA/
│   ├── Correlation_Analysis/
│   ├── Numerical_Distributions/
│   └── Categorical reports and distribution plots
├── Preprocessing/
│   ├── Feature_Standardization/
│   ├── PCA/
│   ├── abnormal_value_treatment.csv
│   ├── feature_selection_report.csv
│   ├── retained_features.csv
│   └── Imputation, encoding and feature engineering reports
└── Model_Training/
    ├── Models/
    ├── Predictions/
    └── Results/
```

The notebook contains the experimental workflow and saved outputs. CSV reports document preprocessing decisions and evaluation metrics. JSON and Joblib artifacts preserve fitted parameters and trained models. Prediction arrays, when included, support evaluation without retraining. Folder descriptions above are illustrative rather than literal filenames.

## Reproducing the experiments

The notebook was developed in Google Colab using Python. Main dependencies include NumPy, pandas, PyArrow, scikit-learn, LightGBM, SciPy, Matplotlib, Seaborn, Joblib, tqdm, threadpoolctl, psutil, kagglehub, and Graphviz.

1. Clone this repository and open `used_car_price_prediction.ipynb` in Google Colab.
2. Install missing dependencies, if necessary:

   ```bash
   pip install numpy pandas pyarrow scikit-learn lightgbm scipy matplotlib seaborn joblib tqdm threadpoolctl psutil kagglehub graphviz
   ```

3. Mount Google Drive and update the notebook's hard-coded input/output paths to match your working environment. Graphviz system binaries may also be required for the architecture diagram.
4. Download the Kaggle dataset using the first notebook cell.
5. Run the notebook sequentially to regenerate intermediate datasets, preprocessing parameters, trained models, and evaluation results. Ensure sufficient disk space for intermediate files, especially the PCA datasets.

The original experiment uses seed 42 and a fixed 80/20 split. Exact numerical results and timings may vary with library versions and hardware. Saved Joblib artifacts should be loaded only from trusted sources and with compatible library versions.

## Limitations and future work

- The evaluation uses a single random holdout split rather than temporal, geographic, or dealership-based validation.
- Frequency encoding and summary statistics for text fields may discard useful information.
- PCA preserves variance rather than optimizing directly for price prediction.
- Model hyperparameters and ensemble weights were not extensively tuned.
- Future work could investigate validation-based stacking or weighted ensembles, alternative categorical encodings, richer text features, and generalization to future listings.

## Acknowledgments

Developed as part of EECS 835 at The University of Kansas. Dataset credit belongs to the original Kaggle dataset provider and underlying data owners.
