# Relatório de Correções: StyleGAN2-ADA e StyleGAN3 no PyTorch 2.5

Este documento resume as investigações e patches aplicados para viabilizar o treinamento de arquiteturas StyleGAN (2 e 3) em GPUs modernas (série RTX 30/40) rodando PyTorch 2.5.

## 1. Bug das "Cores Estranhas" e Colapso (Imagens Idênticas)
Durante o teste de transfer-learning em 512x512, notou-se que o `fakes_init.png` apresentava cores alienígenas, seguido de um *mode collapse* instantâneo no `fakes000000.png` (imagens idênticas). 
O diagnóstico apontou para uma combinação de dois fatores:

* **Incompatibilidade do Checkpoint TF -> PyTorch (Causa da cor corrompida):** 
  O checkpoint `stylegan2-ffhq-512x512.pkl` foi treinado originalmente no TensorFlow. Quando o script `legacy.py` converte e injeta os pesos no gerador PyTorch ADA, ocorrem *missmatches* silenciosos em algumas variáveis das camadas de cor (`ToRGB`), que acabam sendo inicializadas aleatoriamente.
  **Correção:** É mandatório usar checkpoints nativos PyTorch ADA na mesma resolução do dataset alvo para transfer-learning (ex: o modelo oficial `afhqcat` de 512x512).

* **Transbordo Numérico (NaNs) em FP16 (Causa do colapso):**
  Ao calcular gradientes no primeiro passo, a precisão mista (`float16`) estoura o limite em hardwares modernos com os kernels legados, gerando `NaNs` infinitos que destroem o Exponential Moving Average (`G_ema`).
  **Correção:** Injeção da flag `--fp32=1` nos scripts `train.py` (SG3) e `sg2_train.py` para forçar o treinamento em precisão padrão (FP32).

## 2. Patches Aplicados no SG2 e SG3 (PyTorch 2.0+ Compatibility)
A compilação Just-In-Time (JIT) dos plugins CUDA originais da NVIDIA quebram em PyTorch >= 2.0. Os seguintes arquivos em `torch_utils/ops/` (para ambos SG2 e SG3) foram modificados:

* **`grid_sample_gradfix.py`**:
  O binding `aten::grid_sampler_2d_backward` teve sua assinatura alterada no backend do PyTorch 2.0, exigindo agora o argumento `output_mask`.
  **Correção:** Adicionada validação de versão injetando `[ctx.needs_input_grad[1], ctx.needs_input_grad[2]]` caso `torch.__version__.startswith('2.')`.

* **`conv2d_gradfix.py`**:
  O uso do custom op antigo causava instabilidade, lentidão e possíveis chamadas de *NoneType* durante o backward no cuDNN atualizado.
  **Correção:** Modificado o método `_should_use_custom_op()` para sempre retornar `False`, delegando a operação integralmente para `torch.nn.functional.conv2d` e `torch.ops.aten.convolution_backward` (que já possuem excelente performance nas versões atuais).

* **`bias_act.py` e `upfirdn2d.py`**:
  Falhas na compilação do plugin CUDA legados em C++ ou corrupção de memória durante cálculos FP16 com o novo NVCC.
  **Correção:** Modificado o método `_init()` de ambos os arquivos para retornar `False`. Isso desabilita a tentativa de usar os kernels JIT e força o uso das implementações de *fallback* em puro PyTorch (que são perfeitamente estáveis e rápidas atualmente).
