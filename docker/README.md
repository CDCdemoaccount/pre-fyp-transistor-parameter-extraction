# AWS Lambda ARM64 model image

This directory contains the CPU-only inference runtime for `student_distilled.onnx`. A Lambda request contains the two drain-current traces at drain biases `0.1V` and `1.0V`. The handler creates the same eight 40-point channels used by training and uses the fitted label scalers to return physical parameter values.

## Input
- The API accepts two required current arrays and, for each bias, an optional matching voltage array:
  - `id_0.1v` and `id_1.0v` are required.
  - `vgs_0.1v` and `vgs_1.0v` are optional.
- If a gate-voltage array is omitted, the handler uses the 40-point `default_voltage_curve.npy`, evenly spaced in ascending order from `-6.0V` to `50.0V`.
- Sample input format
```json
{
  "vgs_0.1v":[],
  "id_0.1v":[],
  "vgs_1.0v":[],
  "id_1.0v":[]
}
```
- Sample input format (If missing Vgs)
```json
{
  "id_0.1v":[],
  "id_1.0v":[]
}
```
```json
{
  "id_0.1v":[],
  "vgs_1.0v":[],
  "id_1.0v":[]
}
```
```json
{
  "id_0.1v":[],
  "vgs_0.1v":[],
  "id_1.0v":[]
}
```
- The current arrays do not need to contain exactly 40 samples. `src/curve_transform.py` resamples arrays when no matching voltage array is supplied and interpolates arrays onto the target voltage grid when a voltage array is supplied.
- Very short arrays provide less information and may reduce prediction accuracy.
- Provided $V_{gs}$ and $I_d$ arrays must have equal lengths and contain finite numeric values. Negative $I_d$ samples are clamped to zero, matching the training preprocessing.
- $V_{gs}$ samples may be in any order and may fall outside `-6V` to `50V`. Before interpolation, the handler sorts $V_{gs}$ and reorders the paired $I_d$ samples. Target points beyond the supplied $V_{gs}$ range use the nearest endpoint current.
- For reliable predictions, measure $I_d$ at evenly spaced $V_{gs}$ values and keep every $I_d$ sample aligned with its measured $V_{gs}$. The handler does not verify measurement spacing or physical alignment.

> [**WARNING**] If voltage arrays are omitted, the current arrays are interpreted on the default evenly spaced grid. Supplying currents measured on a different grid without supplying the corresponding $V_{gs}$ values can produce a large prediction error.

## Response (If success)
- Successful responses contain the eight predictions in physical label units (format):

```json
{
  "predictions": {
    "mobility": 0,
    "chi0": 0,
    "DOSpeak": 0,
    "DonorConc": 0,
    "DonorEmid": 0,
    "DonorEsig": 0,
    "bandtailconc": 0,
    "bandtailwidth": 0
  }
}
```

## Project architecture
```
- root
  - config
    - config.json # For program configuration
  - model
    - student_distilled.onnx # ONNX model used for inference
  - scaler
    - *.joblib # Scalers used in training, and decoding model outputs
  - src
    - curve_transform.py # Functions for curve transformation
    - input_check.py # Check the original input from Lambda event
    - label_transform.py # Transform the prediction
  - .dockerignore
  - cpuinfo_shim.c # ARM CPU topology compatibility shim
  - Dockerfile
  - lambda_function.py # Main function
  - default_voltage_curve.npy # Default 40-point gate-voltage grid
  - requirements-runtime.txt # Python packages installed in the container image
```

## Local testing on an x86 CPU

Run these commands in PowerShell from this `docker` directory. This builds a separate `linux/amd64` image for testing on an x86-64 machine; do not push this local-test image to the ARM64 Lambda function.

```powershell
docker buildx build --platform linux/amd64 --provenance=false --load -t transistor-inference:local .
docker run --detach --rm --name transistor-inference-local --platform linux/amd64 -p 9000:8080 transistor-inference:local
```

In another PowerShell window, create and send a 40-point request with both voltage curves:

```powershell
$vgs = @(0..39 | ForEach-Object { -6.0 + $_ * (56.0 / 39.0) })
$id01 = @($vgs | ForEach-Object { [Math]::Max(1e-15, 1e-9 * [Math]::Exp($_ / 12.0)) })
$id10 = @($vgs | ForEach-Object { [Math]::Max(1e-15, 1e-8 * [Math]::Exp($_ / 12.0)) })
$body = @{
    "vgs_0.1v" = $vgs
    "id_0.1v"  = $id01
    "vgs_1.0v" = $vgs
    "id_1.0v"  = $id10
} | ConvertTo-Json -Depth 4 -Compress

$result = Invoke-RestMethod `
    -Uri http://localhost:9000/2015-03-31/functions/function/invocations `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
$result.statusCode
$result.body | ConvertFrom-Json
```

The result should have a `statusCode` of `200` and a `predictions` object with all eight physical-unit labels. To verify the optional-voltage behavior, send only the two current arrays:

```powershell
$bodyWithoutVgs = @{
    "id_0.1v" = $id01
    "id_1.0v" = $id10
} | ConvertTo-Json -Depth 4 -Compress

$resultWithoutVgs = Invoke-RestMethod `
    -Uri http://localhost:9000/2015-03-31/functions/function/invocations `
    -Method Post `
    -ContentType "application/json" `
    -Body $bodyWithoutVgs
$resultWithoutVgs.statusCode
$resultWithoutVgs.body | ConvertFrom-Json
```

For a Step Functions test, preferably pass the curve object itself as the Lambda `Payload`. The handler also accepts an event shaped as `{"Payload":"{...curve JSON...}"}` and decodes that string before validation.

Stop and remove the local container when finished:

```powershell
docker stop transistor-inference-local
```

## Build and push the ARM64 Lambda image

Authenticate with the AWS CLI using an identity that can create or use the ECR repository and push images. Select the deployment region and repository name, then get the account ID:

```powershell
aws sts get-caller-identity

$Region = "ap-southeast-2"
$Repository = "transistor-inference"
$AccountId = aws sts get-caller-identity --query Account --output text
$Registry = "${AccountId}.dkr.ecr.${Region}.amazonaws.com"
$ImageUri = "${Registry}/${Repository}:arm64"
```

Create the ECR repository once if it does not already exist:

```powershell
aws ecr create-repository --repository-name $Repository --region $Region
```

If the repository already exists, skip that command. Log Docker into ECR and build/push the ARM64 image directly:

```powershell
aws ecr get-login-password --region $Region |
    docker login --username AWS --password-stdin $Registry

docker buildx build --platform linux/arm64 --provenance=false --push --tag $ImageUri .
```

Run the build from this `docker` directory so the `Dockerfile` can copy the model, scalers, config, and default voltage grid. The resulting image is tagged in ECR as `arm64`. When creating the Lambda function, choose **Container image** and **ARM64** architecture, and use `$ImageUri`. The x86 local-test image above is not the deployment image.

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