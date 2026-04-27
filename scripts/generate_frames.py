"""
Preview rápido: gera N frames aleatórios para avaliar a qualidade do modelo
sem precisar fazer um walk completo.
"""
import argparse
import sys
import pickle
from pathlib import Path
import _env

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def load_generator(pkl_path: str):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    return data["G_ema"].cuda().eval()


def generate_preview(pkl_path: str, count: int, truncation_psi: float, output_dir: Path, seed_start: int):
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Carregando modelo: {pkl_path}")
    G = load_generator(pkl_path)

    for i in tqdm(range(count), desc="Gerando preview"):
        seed = seed_start + i
        z = torch.from_numpy(np.random.RandomState(seed).randn(1, G.z_dim)).cuda()
        with torch.no_grad():
            w = G.mapping(z, None, truncation_psi=truncation_psi)
            img = G.synthesis(w, noise_mode="const")
        img = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)
        Image.fromarray(img[0].cpu().numpy()).save(output_dir / f"preview_seed{seed:05d}.png")

    print(f"\n{count} frames salvos em: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preview rápido do modelo StyleGAN3")
    parser.add_argument("--pkl", required=True, help="Caminho para o .pkl do modelo")
    parser.add_argument("--count", type=int, default=20, help="Número de imagens a gerar (padrão: 20)")
    parser.add_argument("--psi", type=float, default=0.8, help="Truncation psi (padrão: 0.8)")
    parser.add_argument("--seed-start", type=int, default=0, help="Seed inicial (padrão: 0)")
    parser.add_argument("--output-dir", default="./generation/frames", help="Pasta de saída")
    args = parser.parse_args()

    generate_preview(
        pkl_path=args.pkl,
        count=args.count,
        truncation_psi=args.psi,
        output_dir=Path(args.output_dir),
        seed_start=args.seed_start,
    )
