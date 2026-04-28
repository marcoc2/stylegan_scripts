"""
Gera um morphing contínuo entre N imagens projetadas (arquivos .npz).
"""
import argparse
import tempfile
import subprocess
import shutil
import _env
import dnnlib
import legacy
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

def catmull_rom(p0, p1, p2, p3, t):
    """Interpolação Catmull-Rom entre p1 e p2."""
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        2 * p1
        + (-p0 + p2) * t
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
        + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
    )

def load_generator(pkl_path: str):
    with dnnlib.util.open_url(pkl_path) as f:
        data = legacy.load_network_pkl(f)
    return data["G_ema"].cuda().eval()

def load_npz_w(npz_path: str) -> np.ndarray:
    data = np.load(npz_path)
    w = data["w"] # Esperado [1, num_ws, w_dim]
    return w[0]

def w_to_image(G, w: np.ndarray) -> Image.Image:
    w_tensor = torch.from_numpy(w[np.newaxis]).cuda()
    with torch.no_grad():
        img = G.synthesis(w_tensor, noise_mode="const")
    img = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)
    return Image.fromarray(img[0].cpu().numpy())

def generate_morph(
    pkl_path: str,
    npz_files: list,
    duration_seconds: int,
    output_video: Path,
    fps: int,
    loop: bool
):
    # Setup folders
    tmp_dir_obj = tempfile.TemporaryDirectory()
    working_dir = Path(tmp_dir_obj.name)

    print(f"Carregando modelo: {pkl_path}")
    G = load_generator(pkl_path)

    print(f"Carregando {len(npz_files)} vetores W...")
    ws = [load_npz_w(f) for f in npz_files]

    n = len(ws)
    total_frames = duration_seconds * fps
    
    # Se loop for True, conectamos o fim ao início
    num_segments = n if loop else n - 1
    frames_per_segment = total_frames // num_segments
    actual_total_frames = frames_per_segment * num_segments

    print(f"Total: {actual_total_frames} frames ({actual_total_frames / fps:.1f}s a {fps}fps)\n")

    frame_idx = 0
    pbar = tqdm(total=actual_total_frames, desc="Gerando morphing")

    for i in range(num_segments):
        # Seleção de pontos para interpolação (Catmull-Rom requer 4 pontos)
        # Se não for loop, fazemos linear simples ou tratamos bordas
        if loop or n >= 4:
            p0 = ws[(i - 1) % n]
            p1 = ws[i % n]
            p2 = ws[(i + 1) % n]
            p3 = ws[(i + 2) % n]
            
            for t in np.linspace(0, 1, frames_per_segment, endpoint=False):
                w_interp = catmull_rom(p0, p1, p2, p3, t)
                img = w_to_image(G, w_interp)
                img.save(working_dir / f"frame_{frame_idx:06d}.png")
                frame_idx += 1
                pbar.update(1)
        else:
            # Fallback para linear se poucos frames e sem loop
            p1 = ws[i]
            p2 = ws[i+1]
            for t in np.linspace(0, 1, frames_per_segment, endpoint=False):
                w_interp = p1 * (1 - t) + p2 * t
                img = w_to_image(G, w_interp)
                img.save(working_dir / f"frame_{frame_idx:06d}.png")
                frame_idx += 1
                pbar.update(1)

    pbar.close()

    # Montar o vídeo
    print(f"\nMontando vídeo: {output_video}")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(working_dir / "frame_%06d.png"),
        "-c:v", "libx264",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        str(output_video),
    ]
    subprocess.run(cmd)
    
    print("Limpando arquivos temporários...")
    tmp_dir_obj.cleanup()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Morphing entre N arquivos .npz projetados")
    parser.add_argument("--pkl", required=True, help="Caminho para o .pkl do modelo")
    parser.add_argument("--npzs", required=True, help="Lista de arquivos .npz separados por vírgula")
    parser.add_argument("--duration", type=int, default=10, help="Duração total (s)")
    parser.add_argument("--fps", type=int, default=30, help="FPS")
    parser.add_argument("--output-video", default="./generation/videos/morph_real.mp4", help="Caminho de saída")
    parser.add_argument("--loop", action="store_true", help="Faz o vídeo voltar para a primeira imagem no final")
    args = parser.parse_args()

    npz_files = [f.strip() for f in args.npzs.split(",")]
    generate_morph(
        pkl_path=args.pkl,
        npz_files=npz_files,
        duration_seconds=args.duration,
        output_video=Path(args.output_video),
        fps=args.fps,
        loop=args.loop
    )
