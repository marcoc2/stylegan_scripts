"""
Lança o treinamento StyleGAN2-ADA. Wrapper sobre stylegan2-ada-pytorch/train.py.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import _sg2_env
from _sg2_env import PROJECT_ROOT, STYLEGAN2_DIR, VENV_SCRIPTS

DEFAULTS = {
    "gpus": 1,
    "batch": 8,
    "aug": "ada",
    "snap": 1,
    "kimg": 5000,
}

PRETRAINED = {
    "ffhq512": "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/stylegan2-ffhq-512x512.pkl",
    "ffhq1024": "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/stylegan2-ffhq-1024x1024.pkl",
    "metfaces": "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metfaces.pkl",
    "brecahad": "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/brecahad.pkl",
    "afhqcat": "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/afhqcat.pkl",
    "afhqdog": "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/afhqdog.pkl",
    "afhqwild": "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/afhqwild.pkl",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina StyleGAN2-ADA")
    parser.add_argument("--data", required=True, help="Caminho para o .zip do dataset")
    parser.add_argument(
        "--outdir",
        default=str(PROJECT_ROOT / "training" / "runs_sg2"),
        help="Pasta de saída",
    )
    parser.add_argument(
        "--resume",
        default="metfaces",
        help="Checkpoint inicial: usar checkpoints nativos PyTorch ADA ('metfaces', 'afhqcat', 'afhqdog', 'afhqwild', 'brecahad') — NÃO usar 'ffhq512' (TF, causa cores erradas)",
    )
    parser.add_argument("--gpus", type=int, default=DEFAULTS["gpus"])
    parser.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    parser.add_argument(
        "--aug", default=DEFAULTS["aug"], choices=["noaug", "ada", "fixed"]
    )
    parser.add_argument("--kimg", type=int, default=DEFAULTS["kimg"])
    parser.add_argument("--snap", type=int, default=DEFAULTS["snap"])
    parser.add_argument("--metrics", default="none")
    args = parser.parse_args()

    resume = PRETRAINED.get(args.resume, args.resume)

    launcher = Path(__file__).parent / "_sg2_train_launcher.py"
    cmd = [
        str(VENV_SCRIPTS / "python.exe"),
        str(launcher),
        str(STYLEGAN2_DIR / "train.py"),
        f"--outdir={Path(args.outdir).resolve()}",
        f"--data={Path(args.data).resolve()}",
        f"--gpus={args.gpus}",
        f"--batch={args.batch}",
        f"--aug={args.aug}",
        f"--resume={resume}",
        f"--snap={args.snap}",
        f"--kimg={args.kimg}",
        f"--metrics={args.metrics}",
        f"--workers=1",
    ]

    print("Comando de treinamento SG2:")
    print(" ".join(cmd))
    print()

    result = subprocess.run(cmd, cwd=str(STYLEGAN2_DIR))
    sys.exit(result.returncode)
