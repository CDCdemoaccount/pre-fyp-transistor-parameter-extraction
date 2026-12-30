# Transistor Parameter Extraction based on Deep Learning with front-end and back-end design

This project prepares Sentaurus device simulations, trains a model to recover eight transistor parameters from two IV curves, distills and quantizes the model, and provides a single-device inference demo.

## Pipeline
- Create and activate a virtual environment before running the scripts. The recorded training environment used an AMD GPU, so `requirements.txt` is a reference rather than a guarantee that every system needs every listed package. For example, an NVIDIA-GPU setup may not require `tensorflow-directml-plugin`. The activation commands below are for Windows PowerShell:

```bash
python -m venv .venv
(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned)
& .\.venv\Scripts\Activate.ps1
```

Alternatively, if PowerShell execution policy is already configured:
```bash
./.venv/Scripts/Activate.ps1
```

```bash
python -m pip install -r requirements.txt
```

- Run each stage from the project root in order (with the virtual environment activated):

```bash
cd codes
python process.py
python training.py
python distillation.py
python quantize_model.py
python inference_test.py
```

## Scripts for model training and compression
- `codes/process.py` reads each device folder in `data/raw/` (the raw dataset is not included; use the source linked below to obtain it), sorts and deduplicates gate-voltage samples, clamps negative numerical current noise to zero, interpolates both drain currents onto `data/default_voltage_curve.npy`, and calculates four signals at each drain bias: \(I_{d}\), \(\log_{10}I_{d}\), \(\tfrac{dI_{d}}{dV_{gs}}\), and \(\tfrac{d\log_{10}I_{d}}{dV_{gs}}\). Each signal has 40 points, producing an `(N, 40, 8)` input tensor. The logarithm uses a `1e-15` current floor; derivatives use the physical \(V_{gs}\) grid.

- The cleaned table is written to `data/processed.parquet`. Its eight parameter columns are min-max scaled to `[-1, 1]`; `DOSpeak`, `DonorConc`, and `bandtailconc` are log10-transformed before scaling. The fitted per-label scalers are saved as `scaler/<label>.joblib`. To recover physical label values, use `src.label_transform.inverse_transform_labels` (or `inverse_transform` for one label). The input curves remain in their physical feature units in Parquet; training fits an input standardizer on the training split and saves it as `models/input_scaler.joblib`.

- `codes/training.py` trains the baseline model and saves `models/model.keras`. `codes/distillation.py` trains a smaller student against both the scaled labels and teacher predictions, saving `models/student_distilled.keras`. `codes/quantize_model.py` rounds the student weights to FP8 E4M3-FN levels (stored as float32 for TensorFlow execution) and saves `models/student_distilled_fp8.keras`. The final deployed solution uses the distilled model.

- `codes/evaluate_model.py` is an ad-hoc demo for evaluating one device. It asks for a device ID and a model filename under `models/`. For example, use `00000` and `student_distilled_fp8.keras`. It loads only that device's Parquet row, standardizes the curves with `models/input_scaler.joblib`, and inverse-transforms the model predictions and true labels to display physical values.

## Setup
- The pipeline settings (point count, current floor, label names, training hyperparameters, and model widths) are defined in `config/config.json`, and loaded by `src/settings.py`.

## Original model
```
_________________________________________________________________
 Layer (type)                Output Shape              Param #
=================================================================
 iv_curves (InputLayer)      [(None, 40, 8)]           0

 conv1d (Conv1D)             (None, 40, 512)           33280

 layer_normalization (LayerN  (None, 40, 512)          1024
 ormalization)

 dense (Dense)               (None, 40, 128)           65664

 bidirectional (Bidirectiona  (None, 1024)             1972224
 l)

 dense_1 (Dense)             (None, 128)               131200

 output (Dense)              (None, 8)                 1032

=================================================================
Total params: 2,204,424
Trainable params: 2,204,424
Non-trainable params: 0
_________________________________________________________________
```

Configuration (From `config/config.json`)
```json
"model_default_architecture":{
    "Conv1D":{"input":512,"kernel_size":8,"activation":"silu"},
    "Dense1":{"input":128,"activation":"silu"},
    "GRU":{"input":512,"dropout":0.3},
    "Dense2":{"input":128,"activation":"silu"},
    "output":{"activation":"linear"}
}
```

Performance 

| Parameter | Median abs error | Std dev of error |
| --- | --- | --- |
| Mobility (\(\mathrm{cm^2\,V^{-1}\,s^{-1}}\)) | 0.206 | 0.657 |
| Schottky barrier height \((meV)\) | 6.276 | 19.942 |
| Effective density of states (\(\times 10^{13}\,\mathrm{cm^{-2}}\)) | 0.020 | 0.057 |
| Peak donor density (\(\times 10^{13}\,\mathrm{cm^{-2}\,eV^{-1}}\)) | 0.080 | 0.184 |
| Donor energy mid (\(meV\) below conduction band edge) | 4.113 | 9.718 |
| Donor energy width \((meV)\) | 7.859 | 19.563 |
| Peak acceptor band tail density (\(\times 10^{13}\,\mathrm{cm^{-2}\,eV^{-1}}\)) | 0.158 | 0.354 |
| Acceptor band tail energy width \((meV)\) | 13.447 | 36.290 |

> Model size: **25.3MB** (In .keras)

## Compressed model (Feature based distillation)
```
_________________________________________________________________
 Layer (type)                Output Shape              Param #   
=================================================================
 iv_curves (InputLayer)      [(None, 40, 8)]           0         
                                                                 
 conv1d (Conv1D)             (None, 40, 48)            1200      
                                                                 
 layer_normalization (LayerN  (None, 40, 48)           96        
 ormalization)                                                   
                                                                 
 dense (Dense)               (None, 40, 32)            1568      
                                                                 
 bidirectional (Bidirectiona  (None, 128)              37632     
 l)                                                              
                                                                 
 dense_1 (Dense)             (None, 32)                4128      
                                                                 
 output (Dense)              (None, 8)                 264       
                                                                 
=================================================================
Total params: 44,888
Trainable params: 44,888
Non-trainable params: 0
_________________________________________________________________
```

Configuration

```json
{
  "Conv1D":{"input":48,"kernel_size":3,"activation":"silu"},
  "Dense1":{"input":32,"activation":"silu"},
  "GRU":{"input":64,"dropout":0.05},
  "Dense2":{"input":32,"activation":"silu"},
  "output":{"activation":"linear"}
}
```

Performance


| Parameter | Median abs error | Std dev of error |
| --- | --- | --- |
| Mobility (\(\mathrm{cm^2\,V^{-1}\,s^{-1}}\)) | 0.341 | 0.956 |
| Schottky barrier height \((meV)\) | 9.030 | 26.842 |
| Effective density of states (\(\times 10^{13}\,\mathrm{cm^{-2}}\)) | 0.036 | 0.088 |
| Peak donor density (\(\times 10^{13}\,\mathrm{cm^{-2}\,eV^{-1}}\)) | 0.143 | 0.273 |
| Donor energy mid (\(meV\) below conduction band edge) | 7.908 | 15.273 |
| Donor energy width \((meV)\) | 13.450 | 24.940 |
| Peak acceptor band tail density (\(\times 10^{13}\,\mathrm{cm^{-2}\,eV^{-1}}\)) | 0.257 | 0.507 |
| Acceptor band tail energy width \((meV)\) | 24.723 | 45.659 |

> Model size: **599KB** (In .keras)

## Build container image for AWS ECR/Lambda
- See `docker/` for container build and deployment instructions. Docker Desktop and access to an AWS account or another compatible cloud environment are required. If the service is exposed publicly, place appropriate WAF controls, such as Cloudflare rules, in front of it.
- `onnx_conversion.py` converts the distilled Keras model to ONNX for the Lambda container. This avoids requiring the full TensorFlow runtime in the container.

## Front-end
- Please refer to `website_part/`.
- After building the container image, push it to AWS ECR and deploy it as an AWS Lambda container.
- `website_part/transistor.html` sends \(I_{d}\) and \(V_{gs}\) curves at drain-to-source biases \(V_{ds}=0.1\,V\) and \(V_{ds}=1.0\,V\).
- After local validation, the browser sends the payload through a Cloudflare-protected proxy to AWS API Gateway, which routes the request to Lambda.
- The Cloudflare and AWS configuration is not included because it is shared with other projects.

## Declaration and AI assistance
- Used AI: `Google Antigravity`, `GitHub Copilot`

## References
```bibtex
@article{Bennett2026,
  title = {Deep Learning to Automate Parameter Extraction and Model Fitting of Two-Dimensional Transistors},
  volume = {9},
  ISSN = {2639-5274},
  url = {http://dx.doi.org/10.34133/research.1103},
  DOI = {10.34133/research.1103},
  journal = {Research},
  publisher = {American Association for the Advancement of Science (AAAS)},
  author = {Bennett,  Robert K. A. and Uslu,  Jan-Lucas and Gault,  Harmon F. and Khan,  Asir Intisar and Hoang,  Lauren and Peña,  Tara and Neilson,  Kathryn and Song,  Young Suh and Zhang,  Zhepeng and Mannix,  Andrew J. and Pop,  Eric},
  year = {2026},
  month = Jan 
}
```
- Raw data used for training
- [Source](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction)