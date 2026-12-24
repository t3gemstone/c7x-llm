# T3 Foundation Gemstone Project [t3gemstone.org]
# Copyright (C) 2026 T3 Foundation - https://www.t3vakfi.org
# SPDX-License-Identifier: Apache-2.0
import os as _os
HERE=_os.path.dirname(_os.path.abspath(__file__)); WORK=_os.environ.get('C7X_WORK',_os.path.expanduser('~/c7x-llm-work'))
QDIR=_os.environ.get('C7X_QWEN_DIR',WORK+'/model')   # HF dir of the Qwen2-family model to pack (default: Qwen2.5-0.5B)
calib=["The quick brown fox jumps over the lazy dog. In 1969, humans first walked on the Moon, and the world watched on television.",
"def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n\nprint(fibonacci(10))",
"Photosynthesis is the process by which green plants convert sunlight, water and carbon dioxide into glucose and oxygen.",
"The history of the Roman Empire spans centuries of conquest, politics, and cultural change across Europe, Africa and Asia.",
"To install the package, run pip install numpy and then import it in your script. Make sure your Python version is recent enough.",
"Quantum computers use qubits, which can represent both zero and one at the same time, to solve certain problems faster."]
test=["The capital of France is Paris, a city known for the Eiffel Tower and its museums.",
"Machine learning models are trained on large datasets to recognise patterns and make predictions about new data.",
"Once upon a time, in a small village by the sea, there lived an old fisherman who told stories to the children every evening."]
