ARG BUILDPLATFORM
ARG TARGETARCH

FROM --platform=$BUILDPLATFORM public.ecr.aws/lambda/python:3.12 AS runtime-dependencies
ARG TARGETARCH

COPY requirements-runtime.txt /tmp/requirements-runtime.txt
RUN case "$TARGETARCH" in \
        arm64) platform=manylinux_2_27_aarch64 ;; \
        amd64) platform=manylinux_2_27_x86_64 ;; \
        *) echo "Unsupported target architecture: $TARGETARCH" >&2; exit 1 ;; \
    esac \
    && python -m pip install --no-cache-dir \
        --only-binary=:all: \
        --platform "$platform" \
        --python-version 3.12 \
        --implementation cp \
        --abi cp312 \
        --target /opt/runtime \
        -r /tmp/requirements-runtime.txt

FROM public.ecr.aws/lambda/python:3.12 AS shim-builder

RUN dnf install -y gcc \
    && dnf clean all

COPY cpuinfo_shim.c /tmp/cpuinfo_shim.c
RUN gcc -shared -fPIC -O2 \
    -o /opt/cpuinfo_shim.so /tmp/cpuinfo_shim.c -ldl

FROM public.ecr.aws/lambda/python:3.12

COPY --from=runtime-dependencies /opt/runtime/ ${LAMBDA_TASK_ROOT}/

COPY lambda_function.py default_voltage_curve.npy ${LAMBDA_TASK_ROOT}/
COPY model ${LAMBDA_TASK_ROOT}/model/
COPY --from=shim-builder /opt/cpuinfo_shim.so /opt/cpuinfo_shim.so

COPY src ${LAMBDA_TASK_ROOT}/src/
COPY scaler ${LAMBDA_TASK_ROOT}/scaler/
COPY config ${LAMBDA_TASK_ROOT}/config/

ENV LD_PRELOAD=/opt/cpuinfo_shim.so

RUN python -c "import numpy, onnxruntime, sklearn; session = onnxruntime.InferenceSession('/var/task/model/student_distilled.onnx', providers=['CPUExecutionProvider']); assert session.get_inputs()[0].shape[-2:] == [40, 8]; print('ONNX Runtime', onnxruntime.__version__)"

CMD ["lambda_function.lambda_handler"]
