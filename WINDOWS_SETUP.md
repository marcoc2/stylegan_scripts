# Rodando StyleGAN3 no Windows — O que deu errado e como foi resolvido

## O problema

StyleGAN3 compila dois plugins CUDA em tempo de execução via JIT:

- `bias_act_plugin`
- `filtered_lrelu_plugin` (e `upfirdn2d_plugin`)

No Linux isso funciona sem configuração adicional. No Windows, há duas camadas de problema que se somam.

---

## Camada 1: Ninja não encontrado

O PyTorch usa `ninja` como build system para compilar os plugins. O `ninja` Python package instala o binário em `venv\Scripts\ninja.exe`, mas o PyTorch verifica disponibilidade via `shutil.which('ninja')` — que só encontra executáveis no `PATH` do sistema.

**Sintoma:**
```
RuntimeError: Ninja is required to load C++ extensions
```

**Solução parcial:** adicionar `venv\Scripts` ao `PATH` via `os.environ` antes de importar torch.

---

## Camada 2: DLL não encontrada após compilação

Mesmo com o ninja resolvido, o plugin compilava mas falhava ao ser importado.

**Sintoma:**
```
ImportError: DLL load failed while importing bias_act_plugin: The specified module could not be found.
```

O arquivo `.pyd` existia no cache (`%LOCALAPPDATA%\torch_extensions\...`), mas o Windows não conseguia carregar suas dependências de DLL.

**Por quê?** A partir do Python 3.8, o Windows mudou o comportamento de carregamento de DLLs. O `PATH` do processo **não é mais consultado** para resolver dependências de extensões nativas. É necessário registrar os diretórios explicitamente via `os.add_dll_directory()`.

Os diretórios necessários são:
- `venv\Scripts` — para o ninja e DLLs do venv
- `torch\lib` — DLLs internas do PyTorch (`torch_cuda.dll`, etc.)
- `CUDA\vX.X\bin` — DLLs do toolkit CUDA do sistema

**Solução definitiva** — o arquivo `scripts/_env.py`:

```python
import os
import torch
from pathlib import Path

venv_scripts = Path(__file__).parent.parent / "venv" / "Scripts"
cuda_bin = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin")
torch_lib = Path(torch.__file__).parent / "lib"

for d in [torch_lib, cuda_bin, venv_scripts]:
    if d.exists():
        os.add_dll_directory(str(d))
```

Este módulo é importado no topo de todos os scripts antes de qualquer import do stylegan3.

---

## Versões envolvidas

| Componente | Versão |
|---|---|
| Python | 3.10.11 |
| PyTorch | 2.0.1+cu118 |
| CUDA toolkit (sistema) | 12.8 |
| nvcc | 12.8 |
| Windows | 11 Pro |

**Nota sobre versão mismatch:** PyTorch foi instalado com suporte a CUDA 11.8 (`cu118`), mas o sistema tem CUDA 12.8. Isso funciona porque o PyTorch bundla sua própria runtime CUDA em `torch\lib` — o nvcc do sistema é usado apenas para compilar os plugins JIT, e CUDA 12.x é retrocompatível para essa finalidade.

---

## Resumo

Se você clonar este projeto em outra máquina Windows, certifique-se de:

1. Atualizar o caminho do CUDA em `scripts/_env.py` para a versão instalada no sistema
2. Sempre rodar os scripts com `venv\Scripts\python`, não com o Python do sistema
3. Não é necessário rodar pelo "x64 Native Tools Command Prompt" — `_env.py` resolve tudo em runtime
