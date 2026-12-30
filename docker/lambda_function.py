from __future__ import annotations

import base64
import binascii
import json
from typing import Any

import numpy as np
import onnxruntime as ort

from src.curve_transform import generate_curves, resize, to_float_array
from src.label_transform import inverse_transform_labels
from src.settings import (
    CURVE_NAMES,
    LABELS,
    MODEL_PATH,
    N_POINTS,
    VOLTAGE_GRID_PATH,
)
from src.input_check import input_check

ALLOWED_ORIGIN = "https://www.chundickchau.com"
_runtime_session: ort.InferenceSession | None = None


def _cors_headers() -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "Access-Control-Allow-Origin": ALLOWED_ORIGIN,
        "Access-Control-Allow-Headers": "Content-Type,Accept",
        "Access-Control-Allow-Methods": "POST,OPTIONS",
    }


def _response(status_code: int, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": _cors_headers(),
        "body": json.dumps(body, allow_nan=False),
    }


def _is_options_request(event: Any) -> bool:
    if not isinstance(event, dict):
        return False
    if event.get("httpMethod") == "OPTIONS":
        return True
    request_context = event.get("requestContext")
    if isinstance(request_context, dict):
        http = request_context.get("http")
        return isinstance(http, dict) and http.get("method") == "OPTIONS"
    return False


def _get_payload(event: dict[str, Any]) -> dict[str, Any]:
    if "body" in event and event["body"] is not None:
        body = event["body"]
        if event.get("isBase64Encoded") is True:
            if not isinstance(body, str):
                raise TypeError("Base64-encoded request body must be a string.")
            try:
                body = base64.b64decode(body, validate=True).decode("utf-8")
            except (binascii.Error, UnicodeDecodeError) as exc:
                raise ValueError(
                    "Request body is not valid base64-encoded UTF-8."
                ) from exc
        payload = json.loads(body) if isinstance(body, str) else body
    elif "Payload" in event:
        body = event["Payload"]
        payload = json.loads(body) if isinstance(body, str) else body
    else:
        return event

    if not isinstance(payload, dict):
        raise TypeError("Request body must be a JSON object / dictionary")
    return payload


def _get_session() -> ort.InferenceSession:
    global _runtime_session
    if _runtime_session is None:
        _runtime_session = ort.InferenceSession(
            str(MODEL_PATH),
            providers=["CPUExecutionProvider"],
        )
    return _runtime_session


def lambda_handler(event: Any, context: Any) -> dict[str, Any]:
    if _is_options_request(event):
        return {
            "statusCode": 204,
            "headers": _cors_headers(),
            "body": "",
        }

    try:
        if not isinstance(event, dict):
            raise TypeError("Event must be a JSON object / dictionary")

        payload = _get_payload(event)
        vgs_01 = to_float_array(payload, "vgs_0.1v", optional=True)
        id_01 = to_float_array(payload, "id_0.1v")
        vgs_10 = to_float_array(payload, "vgs_1.0v", optional=True)
        id_10 = to_float_array(payload, "id_1.0v")

        input_check(id_01=id_01, vgs_01=vgs_01, id_10=id_10, vgs_10=vgs_10)

        voltage_grid = np.load(VOLTAGE_GRID_PATH).astype(np.float64)
        channels: list[np.ndarray] = []
        for current, voltage in ((id_01, vgs_01), (id_10, vgs_10)):
            if voltage is None:
                current = resize(current, N_POINTS)
            curves = generate_curves(
                current,
                gate_voltage=voltage,
                target_voltage=voltage_grid,
            )
            channels.extend(curves[name] for name in CURVE_NAMES)

        model_input = np.stack(channels, axis=-1).astype(np.float32)[np.newaxis, ...]
        session = _get_session()
        model_output = session.run(
            None,
            {session.get_inputs()[0].name: model_input},
        )[0]
        if model_output.shape != (1, len(LABELS)):
            raise RuntimeError(f"Unexpected model output shape: {model_output.shape}")

        predictions = inverse_transform_labels(model_output)[0]
        if not np.isfinite(predictions).all():
            raise RuntimeError("The model returned non-finite predictions.")
        return _response(
            200,
            {
                "predictions": {
                    label: float(value)
                    for label, value in zip(LABELS, predictions)
                }
            },
        )
    except (TypeError, ValueError) as exc:
        return _response(
            400,
            {
                "error": "Bad Request",
                "message": str(exc),
            },
        )
    except Exception as exc:
        return _response(500, {
            "error": "Internal Server Error",
            "message": str(exc),
        })