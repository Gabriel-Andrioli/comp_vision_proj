"""Download automático, pré-processamento e carregamento do dataset CIFAR-10.

Implementa as diretrizes do trabalho prático de Visão Computacional (UFJF):
    - Download automático via ``torchvision.datasets.CIFAR10`` (armazenado
      localmente em ``data/``, ignorado pelo ``.gitignore`` para não ir ao GitHub).
    - Divisão estratificada fixa do conjunto de treinamento original (50.000
      imagens) em **45.000 para treinamento** e **5.000 para validação**, salva em
      JSON para reprodutibilidade entre todos os experimentos.
    - Manutenção do conjunto de teste (10.000 imagens) separado em função
      dedicada (``carregar_dataloader_teste``), para uso exclusivo após a seleção
      do melhor modelo na validação.

Procure pelos comentários marcados com ``# [ONDE VARIAR: ...]`` para ajustar
pré-processamento, data augmentation, normalização ou parâmetros de carregamento.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# Estatísticas por canal RGB do conjunto de treinamento do CIFAR-10
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# Estatísticas padrão ImageNet (úteis na Etapa 2: Transfer Learning)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CLASSES_CIFAR10 = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def criar_transformacoes(
    # [ONDE VARIAR: ativação/desativação de data augmentation no treinamento]
    usar_data_augmentation: bool = True,
    # [ONDE VARIAR: redimensionamento da entrada (None mantém 32x32; ex.: 224 para ImageNet/TL)]
    tamanho_imagem: int | None = None,
    # [ONDE VARIAR: estatísticas de normalização ("cifar10" ou "imagenet")]
    normalizacao: str = "cifar10",
) -> tuple[transforms.Compose, transforms.Compose]:
    """Cria as composições de transformação para treinamento e avaliação (val/teste).

    A avaliação nunca recebe data augmentation aleatório para garantir métricas
    determinísticas e justas entre experimentos.
    """
    if tamanho_imagem is not None and tamanho_imagem < 1:
        raise ValueError(f"tamanho_imagem deve ser >= 1 ou None; recebido {tamanho_imagem}.")

    chave_norm = normalizacao.strip().lower()
    estatisticas = {
        "cifar10": (CIFAR10_MEAN, CIFAR10_STD),
        "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    }
    if chave_norm not in estatisticas:
        opcoes = ", ".join(sorted(estatisticas))
        raise ValueError(f"Normalização '{normalizacao}' inválida. Opções: {opcoes}.")

    mean, std = estatisticas[chave_norm]

    etapas_comuns: list[object] = []
    if tamanho_imagem is not None:
        etapas_comuns.append(transforms.Resize((tamanho_imagem, tamanho_imagem)))
    etapas_comuns.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])

    # [ONDE VARIAR: técnicas de data augmentation aplicadas apenas ao treino]
    etapas_treino: list[object] = []
    if usar_data_augmentation:
        etapas_treino.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(p=0.5),
            ]
        )
    etapas_treino.extend(etapas_comuns)

    return transforms.Compose(etapas_treino), transforms.Compose(etapas_comuns)


def baixar_cifar10(data_dir: str | Path = "data") -> Path:
    """Baixa os arquivos do CIFAR-10 para ``data_dir`` caso ainda não existam.

    O ``torchvision`` verifica a integridade (MD5) e pula o download se os
    arquivos já estiverem presentes localmente.
    """
    caminho = Path(data_dir)
    caminho.mkdir(parents=True, exist_ok=True)
    datasets.CIFAR10(root=str(caminho), train=True, download=True)
    datasets.CIFAR10(root=str(caminho), train=False, download=True)
    return caminho


def obter_indices_split_estratificado(
    targets: Sequence[int],
    # [ONDE VARIAR: tamanho do conjunto de validação (padrão do trabalho: 5.000)]
    val_size: int = 5000,
    # [ONDE VARIAR: semente da divisão estratificada fixa]
    seed: int = 42,
    split_path: str | Path | None = "splits/cifar10_split.json",
) -> tuple[list[int], list[int]]:
    """Retorna índices fixos (treino, validação) estratificados por classe.

    Se ``split_path`` já existir, carrega os índices salvos e valida se ``seed``,
    ``val_size`` e ``n_total`` correspondem aos solicitados, garantindo a mesma
    divisão em todos os experimentos. Caso contrário, gera e salva o JSON.
    """
    n_total = len(targets)
    if not (0 < val_size < n_total):
        raise ValueError(f"val_size deve estar em (0, {n_total}); recebido {val_size}.")

    caminho_split = Path(split_path) if split_path is not None else None
    if caminho_split is not None and caminho_split.exists():
        dados = json.loads(caminho_split.read_text(encoding="utf-8"))
        if (
            dados.get("seed") != seed
            or dados.get("val_size") != val_size
            or dados.get("n_total") != n_total
        ):
            raise ValueError(
                f"Arquivo de split '{caminho_split}' incompatível com os parâmetros atuais "
                f"(esperado seed={seed}, val_size={val_size}, n_total={n_total}; "
                f"encontrado seed={dados.get('seed')}, val_size={dados.get('val_size')}, "
                f"n_total={dados.get('n_total')})."
            )

        train_indices = [int(i) for i in dados["train_indices"]]
        val_indices = [int(i) for i in dados["val_indices"]]
        set_treino, set_val = set(train_indices), set(val_indices)
        if (
            len(train_indices) + len(val_indices) != n_total
            or len(set_treino & set_val) != 0
            or len(set_treino | set_val) != n_total
        ):
            raise ValueError(f"Índices inválidos ou sobrepostos em '{caminho_split}'.")
        return train_indices, val_indices

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    indices_treino, indices_val = next(splitter.split(np.zeros(n_total), targets))
    train_indices = indices_treino.tolist()
    val_indices = indices_val.tolist()

    if caminho_split is not None:
        caminho_split.parent.mkdir(parents=True, exist_ok=True)
        conteudo = {
            "seed": seed,
            "val_size": val_size,
            "n_total": n_total,
            "train_indices": train_indices,
            "val_indices": val_indices,
        }
        caminho_split.write_text(
            json.dumps(conteudo, separators=(",", ":")),
            encoding="utf-8",
        )

    return train_indices, val_indices


def carregar_dataloaders_treino_val(
    data_dir: str | Path = "data",
    # [ONDE VARIAR: tamanho do batch dos DataLoaders]
    batch_size: int = 64,
    val_size: int = 5000,
    seed: int = 42,
    split_path: str | Path | None = "splits/cifar10_split.json",
    # [ONDE VARIAR: data augmentation, redimensionamento e normalização]
    usar_data_augmentation: bool = True,
    tamanho_imagem: int | None = None,
    normalizacao: str = "cifar10",
    # [ONDE VARIAR: paralelismo de leitura (no Windows, 0 evita sobrecarga de processos)]
    num_workers: int = 0,
    pin_memory: bool | None = None,
    download: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """Baixa (se necessário) e retorna ``(train_loader, val_loader)`` do CIFAR-10.

    Usa duas instâncias separadas do dataset para garantir que a validação nunca
    receba data augmentation aleatório.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size deve ser >= 1; recebido {batch_size}.")

    caminho_dados = Path(data_dir)
    if download:
        caminho_dados.mkdir(parents=True, exist_ok=True)

    transform_treino, transform_eval = criar_transformacoes(
        usar_data_augmentation=usar_data_augmentation,
        tamanho_imagem=tamanho_imagem,
        normalizacao=normalizacao,
    )

    dataset_treino_completo = datasets.CIFAR10(
        root=str(caminho_dados),
        train=True,
        transform=transform_treino,
        download=download,
    )
    dataset_val_completo = datasets.CIFAR10(
        root=str(caminho_dados),
        train=True,
        transform=transform_eval,
        download=False,
    )

    indices_treino, indices_val = obter_indices_split_estratificado(
        dataset_treino_completo.targets,
        val_size=val_size,
        seed=seed,
        split_path=split_path,
    )

    ds_treino = Subset(dataset_treino_completo, indices_treino)
    ds_val = Subset(dataset_val_completo, indices_val)

    usar_pin_memory = torch.cuda.is_available() if pin_memory is None else pin_memory
    gerador = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        ds_treino,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=usar_pin_memory,
        generator=gerador,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=usar_pin_memory,
    )
    return train_loader, val_loader


def carregar_dataloader_teste(
    data_dir: str | Path = "data",
    batch_size: int = 64,
    tamanho_imagem: int | None = None,
    normalizacao: str = "cifar10",
    num_workers: int = 0,
    pin_memory: bool | None = None,
    download: bool = True,
) -> DataLoader:
    """Carrega o conjunto oficial de teste do CIFAR-10 (10.000 imagens).

    IMPORTANTE (conforme enunciado do trabalho): utilizar esta função SOMENTE após
    a seleção final do melhor modelo e dos melhores hiperparâmetros via validação.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size deve ser >= 1; recebido {batch_size}.")

    caminho_dados = Path(data_dir)
    if download:
        caminho_dados.mkdir(parents=True, exist_ok=True)

    _, transform_eval = criar_transformacoes(
        usar_data_augmentation=False,
        tamanho_imagem=tamanho_imagem,
        normalizacao=normalizacao,
    )

    dataset_teste = datasets.CIFAR10(
        root=str(caminho_dados),
        train=False,
        transform=transform_eval,
        download=download,
    )

    usar_pin_memory = torch.cuda.is_available() if pin_memory is None else pin_memory
    return DataLoader(
        dataset_teste,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=usar_pin_memory,
    )
