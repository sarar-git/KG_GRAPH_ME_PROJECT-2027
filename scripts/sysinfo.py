"""Prints the system configuration for the paper's testing-setup paragraph."""
import _path  # noqa
import importlib, platform, subprocess, sys

print("Processor :", platform.processor() or platform.machine())
try:
    import psutil
    print("RAM       :", round(psutil.virtual_memory().total / 2**30, 1), "GB")
except ImportError:
    print("RAM       : (pip install psutil to print)")
try:
    import torch
    print("GPU       :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none visible to PyTorch")
except ImportError:
    pass
print("OS        :", platform.platform())
print("Python    :", sys.version.split()[0])
for m in ["networkx", "faiss", "rank_bm25", "langgraph", "sentence_transformers", "transformers", "torch", "streamlit"]:
    try:
        mod = importlib.import_module(m)
        print(f"{m:22s}:", getattr(mod, "__version__", "installed"))
    except ImportError:
        print(f"{m:22s}: not installed")
try:
    print("Ollama    :", subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip())
except FileNotFoundError:
    print("Ollama    : not found on PATH")
