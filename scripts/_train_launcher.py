"""
Launcher intermediário: configura DLL paths antes de rodar stylegan3/train.py.
Invocado pelo scripts/train.py via subprocess.
"""
import sys
import runpy
import _env  # registra os.add_dll_directory antes de qualquer import torch

if __name__ == "__main__":
    train_script = sys.argv[1]
    sys.argv = sys.argv[1:]  # remove o launcher, train.py vê apenas seus próprios args
    runpy.run_path(train_script, run_name="__main__")
