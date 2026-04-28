"""
Fluxo completo: Projeção de pasta -> Morphing -> Vídeo MP4. Tudo em um comando.
"""
import argparse
import os
import subprocess
import tempfile
import shutil
from pathlib import Path
from tqdm import tqdm
import numpy as np

def run_step(cmd, desc):
    print(f"\n>>> {desc}...")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"Erro no passo: {desc}")
        return False
    return True

def smart_morph(network_pkl, input_dir, output_video, total_duration, steps, fps, loop):
    input_path = Path(input_dir)
    output_path = Path(output_video)
    
    # 1. Preparar cache de projeção para não refazer trabalho à toa
    cache_dir = Path("generation/projection_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # 2. Listar imagens
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    image_files = []
    for ext in extensions:
        image_files.extend(sorted(list(input_path.glob(ext))))

    if not image_files:
        print(f"Nenhuma imagem encontrada em {input_dir}")
        return

    print(f"Encontradas {len(image_files)} imagens para processar.")

    # 3. Projetar cada imagem (se não estiver no cache)
    npz_paths = []
    for img_file in tqdm(image_files, desc="Projetando imagens"):
        # Criamos um ID único baseado no nome da imagem e passos de projeção
        img_id = f"{img_file.stem}_steps{steps}"
        img_cache_dir = cache_dir / img_id
        npz_file = img_cache_dir / "projected_w.npz"
        
        if not npz_file.exists():
            cmd = [
                "venv\\Scripts\\python", "scripts/projector_sg3.py",
                f"--network={network_pkl}",
                f"--target={img_file}",
                f"--outdir={img_cache_dir}",
                f"--num-steps={steps}"
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"\n❌ ERRO ao projetar {img_file.name}:")
                print(result.stderr)
                return
        
        npz_paths.append(str(npz_file))

    # 4. Chamar o morph_images.py para gerar o vídeo final
    print("\nIniciando morphing e montagem do vídeo...")
    npzs_str = ",".join(npz_paths)
    
    morph_cmd = [
        "venv\\Scripts\\python", "scripts/morph_images.py",
        f"--pkl={network_pkl}",
        f"--npzs={npzs_str}",
        f"--duration={total_duration}",
        f"--fps={fps}",
        f"--output-video={output_video}"
    ]
    if loop:
        morph_cmd.append("--loop")
        
    result = subprocess.run(morph_cmd)
    if result.returncode == 0:
        print(f"\n✨ TUDO PRONTO! Seu vídeo está em: {output_video}")
    else:
        print("\n❌ ERRO ao gerar o vídeo final.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="O 'Botão Mágico': De uma pasta de fotos para um vídeo de morphing completo.")
    parser.add_argument("--pkl", required=True, help="Caminho para o modelo .pkl")
    parser.add_argument("--input-dir", required=True, help="Pasta com as fotos originais")
    parser.add_argument("--output", default="./generation/videos/magic_morph.mp4", help="Caminho do vídeo final")
    parser.add_argument("--duration", type=int, default=20, help="Duração total do vídeo (s)")
    parser.add_argument("--steps", type=int, default=500, help="Qualidade da projeção (padrão: 500 para ser mais rápido)")
    parser.add_argument("--fps", type=int, default=30, help="FPS")
    parser.add_argument("--loop", action="store_true", help="Faz o vídeo dar um loop infinito")
    
    args = parser.parse_args()

    smart_morph(
        network_pkl=args.pkl,
        input_dir=args.input_dir,
        output_video=args.output,
        total_duration=args.duration,
        steps=args.steps,
        fps=args.fps,
        loop=args.loop
    )
