# Síntese Numérica e Interpretativa dos Experimentos (Etapas 1, 2 e 3)

Documento de apoio para redação das Seções 2, 3 e 4 do artigo LaTeX. Todos os números abaixo correspondem aos arquivos em `experimentos/` e às tabelas/figuras geradas por `results/analise_comparativa.ipynb` em `results/tabelas/` e `results/figuras/pdf/`.

---

## 1. Etapa 1 — CNN Própria (30 épocas, 32×32, split fixo 45k/5k, `seed=42`)

### 1.1 Contrastes controlados e principais achados

- **Estabilização com Batch Normalization (`01_baseline` vs. `02_proposta_batchnorm`):**
  - `01_baseline` (620.362 params): `train_acc` 87,58% | `val_acc` **83,78%** | `val_loss` 0,4820 | gap +3,80 p.p. | 489,1 s.
  - `02_proposta_batchnorm` (620.586 params): `train_acc` 87,73% | `val_acc` **85,84%** (`+2,06 p.p.`) | `val_loss` 0,4225 | gap +1,89 p.p. | 516,0 s.
  - **Interpretação:** adicionando apenas 224 parâmetros, `BatchNorm2d` normaliza as ativações internas, reduzindo o gap treino–validação e elevando a generalização.

- **Underfitting por regularização excessiva em rede rasa (`02_proposta_batchnorm` vs. `03_proposta_dropout`):**
  - `03_proposta_dropout` (620.586 params): `train_acc` 73,84% | `val_acc` **80,00%** (`-5,84 p.p.`) | `val_loss` 0,5687 | gap -6,16 p.p. | 513,3 s.
  - **Interpretação:** aplicar simultaneamente `Dropout2d(0.1)` nos 3 estágios rasos (`32/64/128`, 1 conv/bloco), `Dropout(0.3)` na cabeça densa e *data augmentation* restringiu demais a capacidade efetiva da rede, derrubando a acurácia de treino para 73,84% (abaixo da validação).

- **Capacidade + Residual + Global Average Pooling (`03_proposta_dropout` vs. `04_proposta_profunda_residual`):**
  - `04_proposta_profunda_residual` (1.222.538 params): `train_acc` 92,98% | `val_acc` **90,80%** (`+10,80 p.p.` sobre `03` e `+4,96 p.p.` sobre `02`) | `val_loss` 0,2798 | gap +2,18 p.p. | 587,9 s | `0,221 ms/img`.
  - **Interpretação:** concentrar parâmetros em blocos convolucionais mais profundos (`64/128/256`, 2 convs/bloco) com atalhos residuais e substituir `Flatten(2048)` por `AdaptiveAvgPool2d((1,1))` (GAP) equilibra capacidade representacional e regularização.

- **Custo computacional sem ganho proporcional (`04_proposta_profunda_residual` vs. `05_proposta_kernel5`):**
  - `05_proposta_kernel5` (3.257.226 params): `train_acc` 95,27% | `val_acc` **90,86%** (`+0,06 p.p.`) | `val_loss` 0,3001 (pior que `04`) | gap +4,41 p.p. | 817,8 s (`+39%` de tempo) | `0,261 ms/img`.
  - **Interpretação:** kernels `5×5` aumentaram os parâmetros em **2,66×** sem melhorar de forma consistente a validação (agravando o *overfitting*), confirmando por que pilhas de convoluções `3×3` são mais eficientes.

- **Ablação isolada de GELU e SGD + sinergia (`04` vs. `07`, `08` e `06` — todas com 1.222.538 params):**
  - `07_proposta_gelu` (`GELU` + `Adam`): `train_acc` 95,18% | `val_acc` **91,76%** (`+0,96 p.p.` sobre `04`) | `val_loss` 0,2601 | gap +3,42 p.p. | 589,8 s.
  - `08_proposta_sgd` (`ReLU` + `SGD+Nesterov`, `lr=0.05`, `wd=5e-4`): `train_acc` 93,40% | `val_acc` **91,44%** (`+0,64 p.p.` sobre `04`) | `val_loss` 0,2586 | gap +1,96 p.p. | 595,0 s.
  - `06_proposta_gelu_sgd` (`GELU` + `SGD+Nesterov`): `train_acc` 93,75% | `val_acc` **92,02%** (`+1,22 p.p.` sobre `04`) | `val_loss` **0,2347** | gap +1,73 p.p. | 621,0 s.
  - **Interpretação:** a suavidade da GELU melhora o fluxo de gradiente para entradas negativas pequenas, enquanto o SGD com momentum/Nesterov, maior `weight_decay` e *cosine annealing* reduz o gap treino–validação (mínimos mais planos). Combinados em `06`, superam ambas as alterações isoladas.

**Figuras de apoio (Etapa 1):** `01_cnn_ablacoes_barras.pdf`, `02_cnn_curvas_arquitetura.pdf`, `03_cnn_curvas_gelu_sgd.pdf`. Tabela: `tabela_cnn_validacao.tex`.

---

## 2. Etapa 2 — Transfer Learning (15 épocas, 224×224, `AdamW`, `AMP`)

### 2.1 ResNet18 (`11.181.642` params totais) vs. MobileNetV2 (`2.236.682` params totais)

- **Backbone congelado (`frozen`):**
  - `09_resnet18_frozen` (5.130 params treináveis = `0,05%`): `val_acc` **87,78%** | `val_loss` 0,3451 | 319,0 s.
  - `13_mobilenetv2_frozen` (12.810 params treináveis = `0,57%`): `val_acc` **87,46%** | `val_loss` 0,3741 | 322,9 s.
  - **Interpretação:** treinar apenas o classificador linear sobre filtros pré-treinados no ImageNet (224×224) fica ~4,2–4,6 p.p. abaixo da CNN própria otimizada (`92,02%`), devido à diferença de domínio e à baixa resolução original (`32×32`) das imagens ampliadas.

- **Descongelamento parcial (`partial` — ~75% dos parâmetros):**
  - `10_resnet18_partial` (`layer4 + fc`, 8.398.858 treináveis = `75,11%`): `val_acc` **95,20%** (`+7,42 p.p.` sobre `frozen`) | `val_loss` 0,2344 | 388,4 s.
  - `14_mobilenetv2_partial` (`features[14..18] + classifier`, 1.694.154 treináveis = `75,74%`): `val_acc` **94,26%** (`+6,80 p.p.` sobre `frozen`) | `val_loss` 0,2380 | 359,5 s.
  - **Interpretação:** adaptar apenas os blocos semânticos finais com `lr_backbone=1e-4` já supera com folga a CNN própria, mantendo baixo tempo de treino (~6 min).

- **Fine-tuning completo (`finetune` — 100% treinável com LR diferencial):**
  - `11_resnet18_finetune`: `val_acc` **96,82%** | `val_loss` **0,1327** | 840,3 s.
  - `15_mobilenetv2_finetune`: `val_acc` **95,48%** | `val_loss` **0,1854** | 910,0 s.
  - **Interpretação:** ajustar toda a rede (incluindo os primeiros filtros para imagens `32×32` reescaladas) com `lr=1e-3` na cabeça e `lr_backbone=1e-4` no *backbone* entrega o melhor desempenho em ambas as arquiteturas.

- **Treinamento do zero (`scratch` — 15 épocas, sem pesos ImageNet):**
  - `12_resnet18_scratch`: `val_acc` **91,00%** | `val_loss` 0,2879 | 812,4 s (`-5,82 p.p.` vs. `finetune`).
  - `16_mobilenetv2_scratch`: `val_acc` **90,20%** | `val_loss` 0,2920 | 908,9 s (`-5,28 p.p.` vs. `finetune`).
  - **Interpretação:** mesmo com arquiteturas muito maiores e 224×224, treinar do zero em 15 épocas converge muito mais devagar e fica abaixo da CNN própria (`92,02%` em 30 épocas) e muito distante do *fine-tuning* pré-treinado.

**Figuras de apoio (Etapa 2):** `04_transfer_estrategias_barras.pdf`, `05_transfer_curvas_convergencia.pdf`. Tabela: `tabela_transfer_validacao.tex`.

---

## 3. Etapa 3 — Comparação Global no Conjunto de Teste (10.000 imagens)

### 3.1 Campeões lado a lado
1. **`06_proposta_gelu_sgd` (CNN própria, `32×32`, RTX 3060):**
   - `1.222.538` params | Acc. teste: **91,73%** | Perda: 0,2595 | Inferência: **0,209 ms/img** (`2,085 s` total).
2. **`15_mobilenetv2_finetune` (Transfer Learning, `224×224`, RTX 4060):**
   - `2.236.682` params (`1,83×` a CNN própria) | Acc. teste: **95,39%** (`+3,66 p.p.`) | Perda: 0,1859 | Inferência: `0,756 ms/img` (`7,561 s` total).
3. **`11_resnet18_finetune` (Transfer Learning, `224×224`, RTX 4060):**
   - `11.181.642` params (`9,15×` a CNN própria e `5,00×` a MobileNetV2) | Acc. teste: **96,28%** (`+4,55 p.p.` sobre CNN própria) | Perda: **0,1562** | Inferência: `0,621 ms/img` (`6,210 s` total).

### 3.2 Análise por classe e confusões
- **Classes mais fáceis (F1 > 94,5% já na CNN própria):** `automobile` (96,31% / 97,29% / 97,70%), `ship` (95,89% / 97,11% / 97,66%) e `truck` (94,51% / 96,38% / 97,19%), além de `frog` e `horse` acima de 97% no Transfer Learning.
- **Classes mais difíceis em todos os modelos:** `cat` (`82,39%` $\to$ `89,96%` $\to$ `91,27%`, maior ganho com ResNet18: `+8,88 p.p.`) e `dog` (`86,30%` $\to$ `91,93%` $\to$ `93,03%`, ganho de `+6,73 p.p.`).
- **Principais confusões na matriz:** o par `cat ↔ dog` concentra o maior volume de erros nos 3 modelos, mas cai drasticamente com Transfer Learning:
  - `06_proposta_gelu_sgd`: **162 erros** (`cat→dog: 86`, `dog→cat: 76`);
  - `15_mobilenetv2_finetune`: **111 erros** (`dog→cat: 58`, `cat→dog: 53`);
  - `11_resnet18_finetune`: **96 erros** (`cat→dog: 51`, `dog→cat: 45`).

### 3.3 Limitações e ressalvas metodológicas para o artigo
- **Trade-off resolução vs. inferência:** ampliar `32×32` para `224×224` eleva em `49×` a área espacial de entrada, explicando por que a inferência da `ResNet18` (`0,621 ms/img`) e da `MobileNetV2` (`0,756 ms/img`, mais fragmentada em operações *depthwise*) é ~3–3,6× mais lenta que a da CNN própria nativa em `32×32` (`0,209 ms/img`), mesmo rodando em uma GPU mais nova.
- **Diferença de hardware e pipeline entre etapas:** a Etapa 1 (`01`–`08`) rodou em Windows / RTX 3060 (`num_workers=0`, sem AMP), enquanto a Etapa 2 (`09`–`16`) rodou em Linux / RTX 4060 (`num_workers=4`, com AMP). Assim, comparações de tempo bruto entre etapas devem citar essa diferença na Seção 2.5 e na discussão.

**Figuras de apoio (Etapa 3):** `06_comparacao_teste_tradeoff.pdf`, `07_teste_f1_por_classe.pdf`, `08_teste_matrizes_confusao_comparativo.pdf`. Tabelas: `tabela_teste_final.tex`, `tabela_teste_por_classe.tex`.
