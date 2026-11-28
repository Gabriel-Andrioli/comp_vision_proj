# Classificação de Imagens no CIFAR-10 — CNN Própria e Transfer Learning

Trabalho Prático da disciplina **Visão Computacional** (Departamento de Ciência da Computação — UFJF).

**Integrantes:**
- David Élder Rodrigues Fraga
- Gabriel Andrioli Fonseca
- Pedro Miana Amaral
- Theo Carvalho de Faria

---

## Estrutura do Projeto

```text
comp_vision_proj/
├── dataset.py                   # Download do CIFAR-10, transforms e split estratificado fixo
├── models.py                    # Arquiteturas próprias (CNNBaseline, BlocoConvolucional, CNNProposta)
├── transfer.py                  # Wrapper de Transfer Learning (ResNet18, MobileNetV2, etc.)
├── utils.py                     # Fábricas de ativação, perda, otimizadores, schedulers e seed
├── trainer.py                   # Loop de treino, checkpoints (weights_only=True), avaliação e plots
├── main.py                      # Ponto de entrada CLI unificado
├── requirements.txt             # Dependências principais
├── splits/
│   └── cifar10_split.json       # Divisão estratificada fixa (45.000 treino / 5.000 validação)
├── scripts/
│   ├── 01_baseline.sh ... 08_proposta_sgd.sh         # Etapa 1: CNN própria (30 épocas)
│   └── 09_resnet18_frozen.sh ... 16_mobilenetv2_scratch.sh  # Etapa 2: Transfer Learning (15 épocas)
├── experimentos/                # Métricas JSON, históricos e gráficos individuais de cada execução
├── results/
│   ├── analise_comparativa.ipynb  # Notebook de análise comparativa global (Etapa 3)
│   ├── figuras/                 # Figuras comparativas vetoriais (pdf/) e rasterizadas (png/)
│   └── tabelas/                 # Tabelas consolidadas em CSV e LaTeX (booktabs)
└── context/
    ├── Trabalho.pdf             # Enunciado do trabalho prático
    └── experiments_analysis.md  # Síntese numérica e interpretativa para o artigo
```

---

## Instalação e Ambiente

O código seleciona automaticamente GPU CUDA quando disponível (`--dispositivo auto`) ou CPU caso contrário (também é possível forçar com `--dispositivo cpu`). Os diretórios `.venv/`, `data/` e pesos `*.pt` ficam fora do versionamento Git.

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1

# Opcional (para GPU NVIDIA CUDA):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Demais dependências:
pip install -r requirements.txt
```

*(Para executar o notebook em `results/`, instale também `nbformat`, `nbclient` e `ipykernel`.)*

---

## Como Reproduzir os Experimentos

### 1. Download e split fixo
O CIFAR-10 é baixado automaticamente para `data/` na primeira execução (ou via `python main.py --apenas-baixar`), reutilizando sempre os mesmos índices de [splits/cifar10_split.json](splits/cifar10_split.json) (`seed=42`).

### 2. Etapa 1 — CNN Própria (30 épocas, 32×32)
```bash
bash scripts/01_baseline.sh
bash scripts/02_proposta_batchnorm.sh
bash scripts/03_proposta_dropout.sh
bash scripts/04_proposta_profunda_residual.sh
bash scripts/05_proposta_kernel5.sh
bash scripts/07_proposta_gelu.sh
bash scripts/08_proposta_sgd.sh
bash scripts/06_proposta_gelu_sgd.sh --avaliar-teste
```

### 3. Etapa 2 — Transfer Learning (15 épocas, 224×224, AMP)
```bash
bash scripts/09_resnet18_frozen.sh
bash scripts/10_resnet18_partial.sh
bash scripts/11_resnet18_finetune.sh --avaliar-teste
bash scripts/12_resnet18_scratch.sh
bash scripts/13_mobilenetv2_frozen.sh
bash scripts/14_mobilenetv2_partial.sh
bash scripts/15_mobilenetv2_finetune.sh --avaliar-teste
bash scripts/16_mobilenetv2_scratch.sh
```

> **Nota sobre checkpoints:** caso `experimentos/<exp>/best_model.pt` já exista localmente, o treino é pulado automaticamente (use `--forcar-treino` para treinar novamente ou `--model-url URL` para baixar um checkpoint hospedado).

### 4. Etapa 3 — Análise Comparativa Global
Execute todas as células de [results/analise_comparativa.ipynb](results/analise_comparativa.ipynb) para regerar as 4 tabelas (`.csv` e `.tex`) em `results/tabelas/` e as 8 figuras (`.pdf` e `.png`) em `results/figuras/` a partir dos JSONs versionados em `experimentos/`.

---

## Resumo dos Resultados no Conjunto Oficial de Teste (10.000 imagens)

| Experimento | Abordagem | Resolução | Parâmetros | Acc. Validação | Acc. Teste | Perda Teste | Inferência (ms/img) | Hardware |
| :--- | :--- | :---: | ---: | :---: | :---: | :---: | :---: | :--- |
| `06_proposta_gelu_sgd` | CNN própria (`GELU` + `SGD`) | 32×32 | 1.222.538 | 92,02% | **91,73%** | 0,2595 | **0,209** | RTX 3060 |
| `11_resnet18_finetune` | ResNet18 (`finetune`) | 224×224 | 11.181.642 | 96,82% | **96,28%** | **0,1562** | 0,621 | RTX 4060 |
| `15_mobilenetv2_finetune` | MobileNetV2 (`finetune`) | 224×224 | 2.236.682 | 95,48% | **95,39%** | 0,1859 | 0,756 | RTX 4060 |

*Nota: a Etapa 1 foi executada em Windows na RTX 3060 (32×32, `num_workers=0`, sem AMP); a Etapa 2 foi executada em Linux na RTX 4060 (224×224, `num_workers=4`, com AMP).*
