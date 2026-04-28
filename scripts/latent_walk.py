"""
Gera frames de um latent walk contínuo no espaço W usando spline de Catmull-Rom.
Garante continuidade de velocidade nos waypoints — sem saltos ou mudanças bruscas de direção.
Produz um loop fechado.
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
    """Interpolação Catmull-Rom entre p1 e p2, usando p0 e p3 como tangentes."""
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


def seed_to_w(G, seed: int, truncation_psi: float) -> np.ndarray:
    z = torch.from_numpy(np.random.RandomState(seed).randn(1, G.z_dim)).cuda()
    with torch.no_grad():
        w = G.mapping(z, None, truncation_psi=truncation_psi)
    return w.cpu().numpy()[0]  # [num_ws, w_dim]


def w_to_image(G, w: np.ndarray) -> Image.Image:
    w_tensor = torch.from_numpy(w[np.newaxis]).cuda()
    with torch.no_grad():
        img = G.synthesis(w_tensor, noise_mode="const")
    img = (img.permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)
    return Image.fromarray(img[0].cpu().numpy())


def generate_walk(
    pkl_path: str,
    seeds: list,
    duration_seconds: int,
    truncation_psi: float,
    output_dir: Path,
    fps: int,
    save_frames: bool,
    output_video: Path,
):
    # Se não for salvar frames, usamos uma pasta temporária
    tmp_dir_obj = None
    if not save_frames:
        tmp_dir_obj = tempfile.TemporaryDirectory()
        working_dir = Path(tmp_dir_obj.name)
    else:
        working_dir = output_dir
        working_dir.mkdir(parents=True, exist_ok=True)

    print(f"Carregando modelo: {pkl_path}")
    G = load_generator(pkl_path)

    n = len(seeds)
    print(f"Gerando vetores W para {n} seeds...")
    ws = [seed_to_w(G, s, truncation_psi) for s in seeds]

    total_frames = duration_seconds * fps
    frames_per_segment = total_frames // n
    total_frames = frames_per_segment * n  # ajusta para divisão exata
    print(f"Total: {total_frames} frames ({total_frames / fps:.1f}s a {fps}fps)\n")

    frame_idx = 0
    pbar = tqdm(total=total_frames, desc="Gerando frames")

    for i in range(n):
        # waypoints com wrap-around para loop fechado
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

    pbar.close()

    # Montar o vídeo usando ffmpeg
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
    result = subprocess.run(cmd)
    if result.returncode == 0:
        print(f"Vídeo salvo com sucesso: {output_video}")
    else:
        print("Erro ao executar ffmpeg. Certifique-se de que ele está no PATH.")

    if not save_frames and tmp_dir_obj:
        print("Limpando frames temporários...")
        tmp_dir_obj.cleanup()
    else:
        print(f"Frames preservados em: {working_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Latent walk contínuo com spline Catmull-Rom")
    parser.add_argument("--pkl", required=True, help="Caminho para o .pkl do modelo")
    parser.add_argument("--seeds", default="42,137,891,234,555,999,777,321", help="Seeds separados por vírgula (mínimo 4)")
    parser.add_argument("--duration", type=int, default=30, help="Duração do vídeo em segundos (padrão: 30)")
    parser.add_argument("--fps", type=int, default=30, help="FPS (padrão: 30)")
    parser.add_argument("--psi", type=float, default=0.8, help="Truncation psi (padrão: 0.8)")
    parser.add_argument("--output-dir", default="./generation/frames", help="Pasta para salvar os frames (se --save-frames for usado)")
    parser.add_argument("--output-video", default="./generation/videos/walk.mp4", help="Caminho do vídeo final")
    parser.add_argument("--save-frames", action="store_true", help="Salva os frames PNG individualmente")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    if len(seeds) < 4:
        print("Catmull-Rom requer pelo menos 4 seeds.")
        raise SystemExit(1)

    generate_walk(
        pkl_path=args.pkl,
        seeds=seeds,
        duration_seconds=args.duration,
        truncation_psi=args.psi,
        output_dir=Path(args.output_dir),
        fps=args.fps,
        save_frames=args.save_frames,
        output_video=Path(args.output_video),
    )
