"""
Gera frames de um latent walk suave no espaço W usando interpolação slerp.
Produz um loop fechado (último ponto retorna ao primeiro).
"""
import argparse
import sys
import pickle
from pathlib import Path
import _env  # configura DLL paths no Windows antes de qualquer import torch/stylegan3

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def slerp(v0: np.ndarray, v1: np.ndarray, t: float) -> np.ndarray:
    dot = np.sum(v0 * v1) / (np.linalg.norm(v0) * np.linalg.norm(v1))
    dot = np.clip(dot, -1.0, 1.0)
    theta = np.arccos(dot) * t
    relative = v1 - v0 * dot
    norm = np.linalg.norm(relative)
    if norm < 1e-8:
        return v0
    relative = relative / norm
    return np.cos(theta) * v0 + np.sin(theta) * relative


def load_generator(pkl_path: str):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    G = data["G_ema"].cuda().eval()
    return G


def seed_to_w(G, seed: int, truncation_psi: float) -> np.ndarray:
    z = torch.from_numpy(np.random.RandomState(seed).randn(1, G.z_dim)).cuda()
    with torch.no_grad():
        w = G.mapping(z, None, truncation_psi=truncation_psi)
    return w.cpu().numpy()


def w_to_image(G, w: np.ndarray) -> Image.Image:
    w_tensor = torch.from_numpy(w[np.newaxis]).cuda()
    with torch.no_grad():
        img = G.synthesis(w_tensor, noise_mode="const")
    img = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)
    return Image.fromarray(img[0].cpu().numpy())


def generate_walk(
    pkl_path: str,
    seeds: list,
    frames_per_segment: int,
    truncation_psi: float,
    output_dir: Path,
    vary_psi: bool,
    fps: int,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Carregando modelo: {pkl_path}")
    G = load_generator(pkl_path)

    print(f"Gerando vetores W para seeds: {seeds}")
    ws = [seed_to_w(G, s, truncation_psi) for s in seeds]
    ws.append(ws[0])  # fecha o loop

    total_frames = frames_per_segment * len(seeds)
    print(f"Total de frames: {total_frames} ({total_frames / fps:.1f}s a {fps}fps)\n")

    frame_idx = 0
    pbar = tqdm(total=total_frames, desc="Gerando frames")
    for i in range(len(ws) - 1):
        for j, t in enumerate(np.linspace(0, 1, frames_per_segment, endpoint=False)):
            if vary_psi:
                psi = truncation_psi + 0.3 * np.sin(frame_idx / fps * 2 * np.pi * 0.1)
                w_a = seed_to_w(G, seeds[i % len(seeds)], psi)
                w_b = seed_to_w(G, seeds[(i + 1) % len(seeds)], psi)
                w_interp = slerp(w_a[0], w_b[0], t)
            else:
                w_interp = slerp(ws[i][0], ws[i + 1][0], t)

            img = w_to_image(G, w_interp)
            img.save(output_dir / f"frame_{frame_idx:06d}.png")
            frame_idx += 1
            pbar.update(1)
    pbar.close()
    print(f"\nFrames salvos em: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Latent walk no espaço W com slerp")
    parser.add_argument("--pkl", required=True, help="Caminho para o .pkl do modelo")
    parser.add_argument("--seeds", default="42,137,891,234,555,999", help="Seeds separados por vírgula")
    parser.add_argument("--frames-per-segment", type=int, default=120, help="Frames entre dois seeds (padrão: 120 = 4s@30fps)")
    parser.add_argument("--fps", type=int, default=30, help="FPS do vídeo final (padrão: 30)")
    parser.add_argument("--psi", type=float, default=0.8, help="Truncation psi (padrão: 0.8)")
    parser.add_argument("--vary-psi", action="store_true", help="Oscila psi ao longo do vídeo para efeito psicodélico")
    parser.add_argument("--output-dir", default="./generation/frames", help="Pasta para salvar os frames")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]

    generate_walk(
        pkl_path=args.pkl,
        seeds=seeds,
        frames_per_segment=args.frames_per_segment,
        truncation_psi=args.psi,
        output_dir=Path(args.output_dir),
        vary_psi=args.vary_psi,
        fps=args.fps,
    )
