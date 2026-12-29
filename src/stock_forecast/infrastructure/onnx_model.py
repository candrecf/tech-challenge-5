"""Inferência com ONNX Runtime, sem depender do framework de treino."""

import numpy as np
import onnxruntime as ort

from stock_forecast.domain.market import FloatArray

INPUT_NAME = "windows"
OUTPUT_NAME = "log_return"


class OnnxReturnModel:
    def __init__(self, payload: bytes) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # rede pequena: mais threads só custam memória
        self._session = ort.InferenceSession(
            payload, sess_options=options, providers=["CPUExecutionProvider"]
        )

    def predict(self, windows: FloatArray) -> FloatArray:
        (output,) = self._session.run([OUTPUT_NAME], {INPUT_NAME: windows.astype(np.float32)})
        return np.asarray(output, dtype=np.float64)
