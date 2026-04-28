"""
Projeta automaticamente todas as imagens de uma pasta.
"""
import argparse
import os
import subprocess
from pathlib import Path
from tqdm import tqdm

def batch_project(network_pkl, input_dir, outdir, num_steps):
    input_path = Path(input_dir)
    output_path = Path(outdir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Suporta formatos comuns de imagem
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    image_files = []
    for ext in extensions:
        image_files.extend(list(input_path.glob(ext)))

    if not image_files:
        print(f"Nenhuma imagem encontrada em {input_dir}")
        return

    print(f"Encontradas {len(image_files)} imagens. Iniciando projeção...")

    for img_file in tqdm(image_files, desc="Processando imagens"):
        img_name = img_file.stem
        img_outdir = output_path / img_name
        
        # Se o .npz já existe, pula (para permitir retomar se cair)
        if (img_outdir / "projected_w.npz").exists():
            continue

        cmd = [
            "venv\\Scripts\\python", "stylegan2-ada-pytorch/projector.py",
            f"--network={network_pkl}",
            f"--target={img_file}",
            f"--outdir={img_outdir}",
            f"--num-steps={num_steps}",
            "--save-video=False" # Desativado por padrão para ser mais rápido no lote
        ]
        
        # Executa o projector oficial da NVIDIA
        subprocess.run(cmd)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Projeta uma pasta inteira de imagens para o StyleGAN")
    parser.add_argument("--network", required=True, help="Caminho para o .pkl do modelo")
    parser.add_argument("--input-dir", required=True, help="Pasta com as imagens de entrada")
    parser.add_argument("--outdir", default="./generation/projected_batch", help="Pasta de saída")
    parser.add_argument("--steps", type=int, default=1000, help="Passos de otimização (padrão: 1000)")
    args = parser.parse_args()

    batch_project(
        network_pkl=args.network,
        input_dir=args.input_dir,
        outdir=args.outdir,
        num_steps=args.steps
    )
