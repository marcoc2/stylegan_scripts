"""
Lança o treinamento StyleGAN3. Wrapper sobre stylegan3/train.py com os defaults do projeto.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import _env
from _env import PROJECT_ROOT, STYLEGAN3_DIR, VENV_SCRIPTS


DEFAULTS = {
    "cfg": "stylegan3-t",
    "gpus": 1,
    "batch": 16,
    "batch_gpu": 4,
    "gamma": 8.2,
    "mirror": 1,
    "snap": 1,
    "kimg": 15000,
}

PRETRAINED = {
    "afhq-512": "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/stylegan3-t-afhqv2-512x512.pkl",
    "ffhq-1024": "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/stylegan3-t-ffhq-1024x1024.pkl",
    "ffhq512": "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/stylegan2-ffhq-512x512.pkl",
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina StyleGAN3")
    parser.add_argument("--data", required=True, help="Caminho para o .zip do dataset")
    parser.add_argument(
        "--outdir",
        default=str(PROJECT_ROOT / "training" / "runs"),
        help="Pasta de saída dos checkpoints",
    )
    parser.add_argument(
        "--resume",
        default="afhq-512",
        help="Checkpoint de partida: 'afhq-512', 'ffhq-1024', ou caminho para .pkl",
    )
    parser.add_argument("--cfg", default=DEFAULTS["cfg"])
    parser.add_argument("--gpus", type=int, default=DEFAULTS["gpus"])
    parser.add_argument("--batch", type=int, default=DEFAULTS["batch"])
    parser.add_argument("--batch-gpu", type=int, default=DEFAULTS["batch_gpu"])
    parser.add_argument("--gamma", type=float, default=DEFAULTS["gamma"])
    parser.add_argument("--cbase", type=int, default=32768, help="Capacity multiplier (use 16384 for 256x256 models)")
    parser.add_argument("--kimg", type=int, default=DEFAULTS["kimg"])
    parser.add_argument("--snap", type=int, default=DEFAULTS["snap"])
    parser.add_argument("--metrics", default="none")
    parser.add_argument("--workers", type=int, default=1, help="DataLoader worker processes (increase for performance)")
    parser.add_argument("--fp32", action="store_true", help="Disable mixed-precision (slower, but prevents NaNs)")
    args = parser.parse_args()

    resume = PRETRAINED.get(args.resume, args.resume)
    if not str(resume).startswith("http"):
        resume = str(Path(resume).resolve())

    launcher = Path(__file__).parent / "_train_launcher.py"
    cmd = [
        str(VENV_SCRIPTS / "python.exe"),
        str(launcher),
        str(STYLEGAN3_DIR / "train.py"),
        f"--outdir={Path(args.outdir).resolve()}",
        f"--data={Path(args.data).resolve()}",
        f"--cfg={args.cfg}",
        f"--gpus={args.gpus}",
        f"--batch={args.batch}",
        f"--batch-gpu={args.batch_gpu}",
        f"--gamma={args.gamma}",
        f"--cbase={args.cbase}",
        f"--mirror={DEFAULTS['mirror']}",
        f"--resume={resume}",
        f"--snap={args.snap}",
        f"--kimg={args.kimg}",
        f"--metrics={args.metrics}",
        f"--workers={args.workers}",
    ]
    if args.fp32:
        cmd.append("--fp32=1")

    print("Comando de treinamento:")
    print(" ".join(cmd))
    print()

    result = subprocess.run(cmd, cwd=str(STYLEGAN3_DIR))
    sys.exit(result.returncode)
