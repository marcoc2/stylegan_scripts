"""
Launcher intermediário para SG2: configura DLL paths antes de rodar stylegan2-ada-pytorch/train.py.
Invocado pelo scripts/sg2_train.py via subprocess.
"""
import sys
import runpy
import _sg2_env  # registra os.add_dll_directory antes de qualquer import torch

if __name__ == "__main__":
    train_script = sys.argv[1]
    sys.argv = sys.argv[1:]  # remove o launcher
    runpy.run_path(train_script, run_name="__main__")
