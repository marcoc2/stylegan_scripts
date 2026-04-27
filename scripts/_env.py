"""
Configura DLL paths necessários para os custom CUDA kernels do StyleGAN3 no Windows.
Deve ser importado antes de qualquer import do stylegan3.
"""
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
STYLEGAN3_DIR = PROJECT_ROOT / "stylegan3"
VENV_SCRIPTS = PROJECT_ROOT / "venv" / "Scripts"
CUDA_BIN = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin")


def setup():
    import torch
    torch_lib = Path(torch.__file__).parent / "lib"

    for d in [torch_lib, CUDA_BIN, VENV_SCRIPTS]:
        if d.exists():
            os.add_dll_directory(str(d))

    os.environ["PATH"] = os.pathsep.join([
        str(VENV_SCRIPTS),
        str(CUDA_BIN),
        str(torch_lib),
        os.environ.get("PATH", ""),
    ])

    if str(STYLEGAN3_DIR) not in sys.path:
        sys.path.insert(0, str(STYLEGAN3_DIR))


setup()
