# StyleGAN3 — Gerador de Vídeo Psicodélico

Pipeline completo para treinar um modelo StyleGAN3 com estética personalizada e gerar vídeos com **latent walks suaves** no espaço W.

## Por que StyleGAN3?

Diferente de modelos de difusão, o StyleGAN3 usa convoluções com alias suprimido — interpolação entre pontos latentes é suave por design, sem flickering. Ideal para vídeos generativos fluidos.

## Hardware

- GPU: RTX 4090 (24GB VRAM)
- OS: Windows 11 + Python 3.10
- CUDA: 12.8 (sistema) / PyTorch cu118

## Estrutura

```
stylegan3/              ← fork dvschultz/stylegan3
venv/                   ← ambiente Python isolado
scripts/
  _env.py               ← fix de DLL paths no Windows (leia WINDOWS_SETUP.md)
  prepare_dataset.py    ← resize/crop/filtro → .zip
  train.py              ← wrapper do treinamento com defaults do projeto
  generate_frames.py    ← preview rápido (N frames aleatórios)
  latent_walk.py        ← interpolação slerp no espaço W
  frames_to_video.py    ← monta .mp4 via ffmpeg
dataset/
  raw/                  ← imagens brutas
  curated/              ← após curadoria manual
  processed/            ← após prepare_dataset.py
training/
  runs/                 ← checkpoints salvos automaticamente
  logs/                 ← tensorboard
generation/
  frames/               ← frames PNG gerados
  videos/               ← vídeos finais .mp4
```

## Setup

```bash
# 1. criar venv e instalar dependências
python -m venv venv
venv\Scripts\pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
venv\Scripts\pip install ninja click pillow scipy requests tqdm imageio-ffmpeg
```

## Fluxo de uso

### 1. Preparar dataset

```bash
venv\Scripts\python scripts\prepare_dataset.py \
    --input dataset\raw \
    --dest dataset\processed.zip \
    --size 512
```

### 2. Treinar

```bash
venv\Scripts\python scripts\train.py \
    --data dataset\processed.zip \
    --resume afhq-512
```

Checkpoints salvos em `training/runs/` a cada 50 kimg. Monitore com:

```bash
venv\Scripts\tensorboard --logdir training\runs
```

### 3. Preview do modelo

```bash
venv\Scripts\python scripts\generate_frames.py \
    --pkl training\runs\<run>\network-snapshot-005000.pkl \
    --count 20
```

### 4. Gerar vídeo

```bash
# gera os frames
venv\Scripts\python scripts\latent_walk.py \
    --pkl training\runs\<run>\network-snapshot-015000.pkl \
    --seeds 42,137,891,234,555,999 \
    --frames-per-segment 120 \
    --vary-psi

# monta o vídeo
venv\Scripts\python scripts\frames_to_video.py \
    --output generation\videos\final.mp4
```

## Dicas de dataset

- Mínimo recomendado: **1.000 imagens coesas**
- Coesão > quantidade: 800 imagens consistentes batem 5.000 heterogêneas
- Fontes: renders 3D abstratos, fractais, microscopias, arte generativa
- Gerar com SDXL (mesmo prompt, seeds variados) é uma estratégia válida
- **Não precisa de captions** — StyleGAN3 é não-condicional

## Estimativas de tempo (RTX 4090)

| Configuração | kimg/h | 15M kimg |
|---|---|---|
| 512px, batch 16, SG3-t | ~800–1200 | ~13–19h |
| 1024px, batch 4, SG3-t | ~150–250 | ~60–100h |

Transfer learning reduz o tempo necessário em ~50–70%.

## Referências

- [StyleGAN3 oficial (Nvidia)](https://github.com/NVlabs/stylegan3)
- [Fork com QoL (Derrick Schultz)](https://github.com/dvschultz/stylegan3)
- [Paper: Alias-Free GAN](https://arxiv.org/abs/2106.12423)
