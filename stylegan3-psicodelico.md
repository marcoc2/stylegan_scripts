# StyleGAN3 — Projeto de Vídeo Psicodélico

> Guia de projeto para usar com Claude Code. Descreve o objetivo, stack, estrutura e tarefas.

---

## Objetivo

Treinar um modelo StyleGAN3 com uma estética visual específica (psicodélica/generativa) e gerar vídeos com **consistência temporal** usando latent walks no espaço W. A consistência vem da arquitetura do StyleGAN3, que usa convoluções com alias suprimido — ao contrário de modelos de difusão, a interpolação entre pontos latentes é suave por design.

---

## Hardware e Ambiente

- **GPU:** RTX 4090 (24GB VRAM)
- **SO:** Linux (recomendado) ou WSL2 no Windows
- **CUDA:** 11.8 ou 12.1
- **Python:** 3.9–3.11
- **Resolução alvo:** 512px (fase 1) → 1024px (fase 2, opcional)

---

## Stack

| Componente | Ferramenta |
|---|---|
| Modelo base | StyleGAN3 (fork Derrick Schultz) |
| Ambiente | Conda + requirements oficiais |
| Geração de vídeo | ffmpeg |
| Interpolação | slerp no espaço W (script customizado) |
| Curadoria de dataset | Python PIL / script de crop/resize |
| Monitoramento | Tensorboard |

---

## Estrutura do Projeto

```
stylegan3-psicodelico/
│
├── dataset/
│   ├── raw/                  # Imagens brutas coletadas
│   ├── curated/              # Após curadoria manual
│   └── processed/            # Após dataset_tool.py (output: .zip)
│
├── training/
│   ├── runs/                 # Checkpoints salvos automaticamente
│   └── logs/                 # Tensorboard logs
│
├── generation/
│   ├── latents/              # Seeds e vetores W salvos em .npy
│   ├── frames/               # Frames PNG gerados
│   └── videos/               # Vídeos finais .mp4
│
├── scripts/
│   ├── prepare_dataset.py    # Resize, crop, filtro de qualidade
│   ├── latent_walk.py        # Interpolação slerp no espaço W
│   ├── generate_frames.py    # Geração em batch de frames
│   └── frames_to_video.py    # Montagem final com ffmpeg
│
├── stylegan3/                # Repositório clonado (submodule)
│
└── PROJETO.md                # Este arquivo
```

---

## Setup Inicial

### 1. Clonar o repositório

```bash
# Fork com QoL features (recomendado sobre o oficial da Nvidia)
git clone https://github.com/dvschultz/stylegan3
cd stylegan3

# Instalar dependências
pip install -r requirements.txt

# Verificar CUDA
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 2. Preparar o dataset

```bash
# Redimensionar e converter para quadrado 512x512
python scripts/prepare_dataset.py \
    --input ./dataset/curated \
    --output ./dataset/processed_raw \
    --size 512

# Converter para formato ZIP do StyleGAN3
python dataset_tool.py \
    --source=./dataset/processed_raw \
    --dest=./dataset/processed.zip \
    --resolution=512x512
```

### 3. Baixar checkpoint público (transfer learning)

```bash
# FFHQ 1024px (boa base geral)
wget https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/stylegan3-t-ffhq-1024x1024.pkl \
    -O training/pretrained/ffhq-1024.pkl

# AFHQ v2 512px (animais, texturas mais orgânicas — ótimo ponto de partida para psicodélico)
wget https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/stylegan3-t-afhqv2-512x512.pkl \
    -O training/pretrained/afhq-512.pkl
```

---

## Treinamento

### Comando principal (512px, transfer learning)

```bash
python train.py \
    --outdir=./training/runs \
    --data=./dataset/processed.zip \
    --cfg=stylegan3-t \
    --gpus=1 \
    --batch=16 \
    --batch-gpu=4 \
    --gamma=8.2 \
    --mirror=1 \
    --kimg=15000 \
    --snap=50 \
    --resume=./training/pretrained/afhq-512.pkl \
    --metrics=none
```

### Parâmetros importantes

| Parâmetro | Valor | Descrição |
|---|---|---|
| `--cfg` | `stylegan3-t` | Translação equivariante (mais leve que `-r`) |
| `--batch` | `16` | Batch total. Reduza para `8` se der OOM |
| `--batch-gpu` | `4` | Batch por GPU (acumula gradiente automaticamente) |
| `--gamma` | `8.2` | R1 regularization. Valores maiores = mais estabilidade |
| `--mirror` | `1` | Data augmentation com flip horizontal |
| `--kimg` | `15000` | Total de imagens vistas (15M). Bom ponto de parada inicial |
| `--snap` | `50` | Salva checkpoint a cada 50 kimg |
| `--resume` | `.pkl` | Checkpoint de partida (transfer learning) |
| `--metrics` | `none` | Desativa FID para economizar tempo/memória |

### Monitorar com Tensorboard

```bash
tensorboard --logdir=./training/runs
# Acesse: http://localhost:6006
```

---

## Geração de Vídeo

### Script de latent walk com slerp

```python
# scripts/latent_walk.py
import numpy as np
import torch
import dnnlib
import legacy

def slerp(v0, v1, t):
    """Interpolação esférica entre dois vetores."""
    dot = np.sum(v0 * v1) / (np.linalg.norm(v0) * np.linalg.norm(v1))
    dot = np.clip(dot, -1, 1)
    theta = np.arccos(dot) * t
    relative = v1 - v0 * dot
    relative = relative / np.linalg.norm(relative)
    return np.cos(theta) * v0 + np.sin(theta) * relative

def generate_latent_walk(
    network_pkl,
    seeds,
    frames_per_segment=120,   # 4 segundos a 30fps
    truncation_psi=0.8,
    output_dir="./generation/frames"
):
    with dnnlib.util.open_url(network_pkl) as f:
        G = legacy.load_network_pkl(f)['G_ema'].cuda()

    # Gera vetores W para cada seed
    ws = []
    for seed in seeds:
        z = torch.from_numpy(np.random.RandomState(seed).randn(1, G.z_dim)).cuda()
        w = G.mapping(z, None, truncation_psi=truncation_psi)
        ws.append(w.cpu().numpy())

    # Fecha o loop (último ponto volta ao primeiro)
    ws.append(ws[0])

    # Interpola e gera frames
    frame_idx = 0
    for i in range(len(ws) - 1):
        for t in np.linspace(0, 1, frames_per_segment, endpoint=False):
            w_interp = slerp(ws[i][0], ws[i+1][0], t)
            w_tensor = torch.from_numpy(w_interp[np.newaxis]).cuda()
            img = G.synthesis(w_tensor, noise_mode='const')
            img = (img.permute(0,2,3,1) * 127.5 + 128).clamp(0,255).to(torch.uint8)
            # salvar como PNG...
            frame_idx += 1

if __name__ == "__main__":
    generate_latent_walk(
        network_pkl="./training/runs/00000-stylegan3-t/network-snapshot-010000.pkl",
        seeds=[42, 137, 891, 234, 555, 999],
        frames_per_segment=120,
        truncation_psi=0.8
    )
```

### Montar vídeo com ffmpeg

```bash
ffmpeg \
    -framerate 30 \
    -pattern_type glob \
    -i './generation/frames/*.png' \
    -c:v libx264 \
    -crf 18 \
    -pix_fmt yuv420p \
    ./generation/videos/output.mp4
```

---

## Técnicas Psicodélicas

### Variar truncation durante o vídeo
```python
# Oscila entre 0.5 e 1.2 ao longo do vídeo
# Valores > 1.0 saem da distribuição e ficam "bizarros"
psi = 0.7 + 0.5 * np.sin(frame_idx / fps * 2 * np.pi * 0.1)
```

### Walk no espaço Z em vez de W
- Z é mais "caótico" e gera transições menos suaves, mas mais surpreendentes
- W (gerado pelo mapping network) é mais semântico e suave

### Noise injection walk
- O StyleGAN3 tem layers de ruído estocástico
- Animar o seed do ruído cria micro-variações na textura sem mudar a "identidade" da imagem

### Múltiplos modelos
- Treinar 2-3 modelos com estéticas diferentes e interpolar os checkpoints
- `lerp(pkl_A, pkl_B, t)` nos pesos do gerador — técnica chamada model interpolation

---

## Dicas de Dataset para Estética Psicodélica

- **Quantidade mínima:** 1.000 imagens (resultado mediano). Ideal: 5.000–10.000
- **Curadoria é tudo:** melhor 800 imagens coesas do que 5.000 heterogêneas
- **Fontes úteis:** renders 3D abstratos, fractais, microscopias, fotografias de fluidos, arte generativa de Processing/p5.js
- **Evitar:** fundos brancos, fotos realistas de pessoas/objetos, imagens muito diferentes entre si
- **Augmentation:** `--mirror=1` é seguro para abstratos. Evite rotação agressiva (quebra a equivariância do SG3-r)

---

## Estimativas de Tempo (RTX 4090)

| Configuração | kimg/h | 15M kimg |
|---|---|---|
| 512px, batch 16, SG3-t | ~800–1200 | ~13–19h |
| 512px, batch 16, SG3-r | ~500–800 | ~19–30h |
| 1024px, batch 4, SG3-t | ~150–250 | ~60–100h |

> Transfer learning de um checkpoint público reduz o tempo necessário de kimg em ~50–70%.

---

## Tarefas para o Claude Code

Ao iniciar uma sessão com Claude Code neste projeto, você pode pedir:

1. **"Criar o script `prepare_dataset.py` completo"** — com PIL, filtro de resolução mínima, crop central e exportação
2. **"Implementar o `latent_walk.py` completo"** — com slerp, suporte a múltiplos seeds, barra de progresso
3. **"Criar um script de preview rápido"** — gera 20 frames aleatórios para avaliar o modelo sem fazer walk completo
4. **"Configurar o ambiente conda"** — gerar `environment.yml` compatível com CUDA 11.8/12.1
5. **"Script de model interpolation"** — interpolar pesos entre dois `.pkl` e gerar frames de comparação
6. **"Automatizar o pipeline completo"** — um único script que gera frames + monta vídeo + aplica efeitos com ffmpeg

---

## Referências

- [StyleGAN3 oficial (Nvidia)](https://github.com/NVlabs/stylegan3)
- [Fork com QoL (Derrick Schultz)](https://github.com/dvschultz/stylegan3)
- [Paper: Alias-Free GAN](https://arxiv.org/abs/2106.12423)
- [Checkpoints NGC (Nvidia)](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/research/models/stylegan3)
- [Guia de latent space exploration](https://github.com/dvschultz/ml-art-colabs)
