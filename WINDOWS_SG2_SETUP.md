# Setup do StyleGAN2-ADA-PyTorch no Windows (PyTorch 2.x+)

O repositório original do `stylegan2-ada-pytorch` foi desenhado para rodar com **PyTorch 1.7 a 1.9**. Ao tentar executar esse código legado em placas de vídeo modernas (como a RTX 4090) com versões atuais do PyTorch (2.0 ou superior, como a 2.5.1), você invariavelmente esbarra em quebras na compilação *Just-In-Time* (JIT) dos kernels customizados em C++ da NVIDIA.

Este documento detalha os problemas técnicos encontrados durante a migração e como eles foram resolvidos no ambiente deste projeto.

---

## 1. Falta de Dependência Oculta (`psutil`)

**O Problema:**
O script `train.py` do SG2 importa silenciosamente a biblioteca `psutil` dentro do módulo interno `training_loop.py` para monitorar consumo de memória, mas essa biblioteca não é nativa do Python e muitas vezes não consta nas documentações genéricas.
**O Erro:** `ModuleNotFoundError: No module named 'psutil'`
**A Solução:** Simplesmente adicionar `psutil` às dependências do ambiente virtual (`pip install psutil`).

---

## 2. Quebra do Backward Pass Customizado (`grid_sampler_2d_backward`)

**O Problema:**
Para fazer o *Data Augmentation* adaptativo (ADA), a rede treina calculando a segunda derivada em relação aos grids de imagem. Como o PyTorch 1.x nativo não suportava isso corretamente, a NVIDIA escreveu um hack em C++ chamado `grid_sample_gradfix.py` que puxava a função interna `aten::grid_sampler_2d_backward` do PyTorch.

No entanto, o PyTorch 2.x **mudou a assinatura** dessa função na API C++. Ela passou a exigir um 7º argumento chamado `output_mask` (uma array booleana de dois itens) para dizer à engine quais gradientes precisam ser calculados.

**O Erro no PyTorch 2.x:**
1. `TypeError: 'tuple' object is not callable` (Pois a função `_jit_get_operation` agora retorna uma tupla).
2. `aten::grid_sampler_2d_backward() is missing value for argument 'output_mask'`.

**A Solução Aplicada:**
Editamos o arquivo `torch_utils/ops/grid_sample_gradfix.py` para injetar a máscara dinamicamente caso detecte a versão 2 do PyTorch.

```python
# Correção em grid_sample_gradfix.py
op = torch._C._jit_get_operation('aten::grid_sampler_2d_backward')[0] # Pega o índice [0] da tupla
if torch.__version__.startswith('2.'):
    # Envia os booleanos exigidos pela nova API: [ctx.needs_input_grad[1], ctx.needs_input_grad[2]]
    grad_input, grad_grid = op(grad_output, input, grid, 0, 0, False, [ctx.needs_input_grad[1], ctx.needs_input_grad[2]])
else:
    grad_input, grad_grid = op(grad_output, input, grid, 0, 0, False)
```
Também foi necessário remover o limitador que impedia a compilação de acontecer se a versão não fosse `1.7`, `1.8` ou `1.9`.

---

## 3. Sobrecarga Desnecessária e Quebrada de Convolução (`conv2d_gradfix`)

**O Problema:**
Semelhante ao `grid_sample`, a NVIDIA criou o `conv2d_gradfix.py` para acelerar os gradientes de peso usando chamadas cruas ao cuDNN (`aten::cudnn_convolution_backward_weight`). No PyTorch 2.0+, essa função foi renomeada e re-arquitetada internamente para `aten::convolution_backward`, o que faz a chamada original retornar um objeto Nulo e dar *crash* imediato (`TypeError: 'NoneType' object is not callable`).

**A Solução Aplicada:**
Nas versões modernas do PyTorch, o método padrão `torch.nn.functional.conv2d` já implementa corretamente as derivadas de alta ordem com excelente performance. Portanto, a solução foi **desativar definitivamente** a compilação desse plugin específico, forçando o script a fazer *fallback* para o PyTorch nativo.

```python
# Correção em conv2d_gradfix.py
def _should_use_custom_op(input):
    return False # Ignora o fix legado e usa o F.conv2d nativo
```

---

## Conclusão

Com esses ajustes e a correta configuração das DLLs do ambiente (`_sg2_env.py`), o StyleGAN2-ADA pode rodar tranquilamente na mesma instalação CUDA (12.x) que suporta seus outros projetos de Deep Learning atuais.
