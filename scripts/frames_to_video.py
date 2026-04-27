"""
Monta os frames PNG em um vídeo .mp4 usando ffmpeg.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def frames_to_video(frames_dir: Path, output: Path, fps: int, crf: int):
    if not frames_dir.exists():
        print(f"Pasta de frames não encontrada: {frames_dir}")
        sys.exit(1)

    frames = sorted(frames_dir.glob("*.png"))
    if not frames:
        print(f"Nenhum frame .png encontrado em {frames_dir}")
        sys.exit(1)

    print(f"Encontrados {len(frames)} frames")
    output.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(frames_dir / "frame_%06d.png"),
        "-c:v", "libx264",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        str(output),
    ]
    print(f"Montando vídeo: {output}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print("ffmpeg falhou. Verifique se o ffmpeg está instalado e no PATH.")
        sys.exit(1)
    print(f"Vídeo salvo em: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Monta frames PNG em vídeo MP4")
    parser.add_argument("--frames-dir", default="./generation/frames", help="Pasta com os frames")
    parser.add_argument("--output", default="./generation/videos/output.mp4", help="Caminho do vídeo de saída")
    parser.add_argument("--fps", type=int, default=30, help="FPS do vídeo (padrão: 30)")
    parser.add_argument("--crf", type=int, default=18, help="CRF de qualidade libx264 (padrão: 18, menor = melhor)")
    args = parser.parse_args()

    frames_to_video(
        frames_dir=Path(args.frames_dir),
        output=Path(args.output),
        fps=args.fps,
        crf=args.crf,
    )
