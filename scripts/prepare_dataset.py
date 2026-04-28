"""
Prepara dataset para treinamento StyleGAN3.
Redimensiona/crop para quadrado, filtra resolução mínima, exporta .zip via dataset_tool.
"""
import argparse
import sys
import shutil
from pathlib import Path
from PIL import Image
from tqdm import tqdm

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def center_crop_square(img: Image.Image) -> Image.Image:
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def prepare(input_dir: Path, output_dir: Path, size: int, min_size: int):
    if output_dir.exists():
        print(f"Limpando pasta temporária: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = [f for f in input_dir.rglob("*") if f.suffix.lower() in VALID_EXTS]
    if not files:
        print(f"Nenhuma imagem encontrada em {input_dir}")
        sys.exit(1)

    skipped = 0
    saved = 0
    for f in tqdm(files, desc="Processando imagens"):
        try:
            img = Image.open(f)
            if img.mode in ("RGBA", "LA", "P"):
                background = Image.new("RGB", img.size, (255, 255, 255))
                alpha = img.convert("RGBA").split()[3]
                background.paste(img.convert("RGBA"), mask=alpha)
                img = background
            else:
                img = img.convert("RGB")
        except Exception as e:
            print(f"Erro ao abrir {f}: {e}")
            skipped += 1
            continue

        w, h = img.size
        if min(w, h) < min_size:
            skipped += 1
            continue

        img = center_crop_square(img)
        img = img.resize((size, size), Image.LANCZOS)
        out_path = output_dir / f"{f.stem}.png"
        img.save(out_path, "PNG")
        saved += 1

    print(f"\nSalvas: {saved} | Ignoradas: {skipped}")
    return saved


def run_dataset_tool(output_dir: Path, dest_zip: Path, size: int):
    import subprocess
    stylegan3_dir = Path(__file__).parent.parent / "stylegan3"
    python = Path(__file__).parent.parent / "venv" / "Scripts" / "python.exe"
    cmd = [
        str(python),
        str(stylegan3_dir / "dataset_tool.py"),
        f"--source={output_dir.resolve()}",
        f"--dest={dest_zip.resolve()}",
        f"--resolution={size}x{size}",
    ]
    print(f"\nRodando dataset_tool.py...")
    result = subprocess.run(cmd, cwd=stylegan3_dir)
    if result.returncode != 0:
        print("dataset_tool.py falhou.")
        sys.exit(1)
    print(f"ZIP criado em: {dest_zip}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepara dataset para StyleGAN3")
    parser.add_argument("--input", required=True, help="Pasta com imagens brutas")
    parser.add_argument("--output-raw", default=None, help="Pasta intermediária com PNGs processados")
    parser.add_argument("--dest", required=True, help="Destino do .zip final")
    parser.add_argument("--size", type=int, default=512, help="Resolução alvo (padrão: 512)")
    parser.add_argument("--min-size", type=int, default=256, help="Resolução mínima da imagem original (padrão: 256)")
    args = parser.parse_args()

    input_dir = Path(args.input)
    dest_zip = Path(args.dest)
    output_raw = Path(args.output_raw) if args.output_raw else dest_zip.parent / "processed_raw"

    if not input_dir.exists():
        print(f"Pasta de entrada não encontrada: {input_dir}")
        sys.exit(1)

    count = prepare(input_dir, output_raw, args.size, args.min_size)
    if count == 0:
        print("Nenhuma imagem passou nos filtros.")
        sys.exit(1)

    run_dataset_tool(output_raw, dest_zip, args.size)
