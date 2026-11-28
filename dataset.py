"""Carregamento e divisão estratificada do CIFAR-10."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Estatísticas CIFAR-10
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# Estatísticas ImageNet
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
    usar_data_augmentation: bool = True,
    tamanho_imagem: int | None = None,
    normalizacao: str = "cifar10",
) -> tuple[transforms.Compose, transforms.Compose]:
    """Cria transformações de treino e avaliação."""
    if tamanho_imagem is not None and tamanho_imagem < 1:
        raise ValueError(f"tamanho_imagem deve ser >= 1 ou None; recebido {tamanho_imagem}.")

    chave_norm = normalizacao.strip().lower()
    if chave_norm == "cifar10":
        mean, std = CIFAR10_MEAN, CIFAR10_STD
    elif chave_norm == "imagenet":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    else:
        raise ValueError(f"Normalização '{normalizacao}' inválida. Opções: cifar10, imagenet.")

    etapas_comuns: list[object] = []
    if tamanho_imagem is not None:
        etapas_comuns.append(transforms.Resize((tamanho_imagem, tamanho_imagem)))
    etapas_comuns.append(transforms.ToTensor())
    etapas_comuns.append(transforms.Normalize(mean, std))

    # Data augmentation apenas no treino
    etapas_treino: list[object] = []
    if usar_data_augmentation:
        etapas_treino.append(transforms.RandomCrop(32, padding=4))
        etapas_treino.append(transforms.RandomHorizontalFlip(p=0.5))
    etapas_treino.extend(etapas_comuns)

    return transforms.Compose(etapas_treino), transforms.Compose(etapas_comuns)


def baixar_cifar10(data_dir: str | Path = "data") -> Path:
    """Baixa o CIFAR-10 localmente se ausente."""
    caminho = Path(data_dir)
    caminho.mkdir(parents=True, exist_ok=True)
    datasets.CIFAR10(root=str(caminho), train=True, download=True)
    datasets.CIFAR10(root=str(caminho), train=False, download=True)
    return caminho


def obter_indices_split_estratificado(
    targets: Sequence[int],
    val_size: int = 5000,
    seed: int = 42,
    split_path: str | Path | None = "splits/cifar10_split.json",
) -> tuple[list[int], list[int]]:
    """Retorna índices fixos (treino, validação) estratificados por classe."""
    n_total = len(targets)
    if not (0 < val_size < n_total):
        raise ValueError(f"val_size deve estar em (0, {n_total}); recebido {val_size}.")

    if split_path is not None:
        caminho_split = Path(split_path)
    else:
        caminho_split = None

    # Reutiliza split salvo
    if caminho_split is not None and caminho_split.exists():
        dados = json.loads(caminho_split.read_text(encoding="utf-8"))
        mesmo_seed = dados.get("seed") == seed
        mesmo_val_size = dados.get("val_size") == val_size
        mesmo_total = dados.get("n_total") == n_total

        if not (mesmo_seed and mesmo_val_size and mesmo_total):
            raise ValueError(
                f"Arquivo de split '{caminho_split}' incompatível com os parâmetros atuais "
                f"(esperado seed={seed}, val_size={val_size}, n_total={n_total}; "
                f"encontrado seed={dados.get('seed')}, val_size={dados.get('val_size')}, "
                f"n_total={dados.get('n_total')})."
            )

        train_indices = [int(i) for i in dados["train_indices"]]
        val_indices = [int(i) for i in dados["val_indices"]]

        set_treino = set(train_indices)
        set_val = set(val_indices)
        total_bate = len(train_indices) + len(val_indices) == n_total
        sem_sobreposicao = len(set_treino & set_val) == 0
        cobre_tudo = len(set_treino | set_val) == n_total

        if not (total_bate and sem_sobreposicao and cobre_tudo):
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
    batch_size: int = 64,
    val_size: int = 5000,
    seed: int = 42,
    split_path: str | Path | None = "splits/cifar10_split.json",
    usar_data_augmentation: bool = True,
    tamanho_imagem: int | None = None,
    normalizacao: str = "cifar10",
    num_workers: int = 0,
    pin_memory: bool | None = None,
    download: bool = True,
) -> tuple[DataLoader, DataLoader]:
    """Retorna os DataLoaders de treino e validação do CIFAR-10."""
    if batch_size < 1:
        raise ValueError(f"batch_size deve ser >= 1; recebido {batch_size}.")
    if num_workers < 0:
        raise ValueError(f"num_workers deve ser >= 0; recebido {num_workers}.")

    caminho_dados = Path(data_dir)
    if download:
        caminho_dados.mkdir(parents=True, exist_ok=True)

    transform_treino, transform_eval = criar_transformacoes(
        usar_data_augmentation=usar_data_augmentation,
        tamanho_imagem=tamanho_imagem,
        normalizacao=normalizacao,
    )

    # Instâncias separadas isolam augmentation da validação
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

    if pin_memory is None:
        usar_pin_memory = torch.cuda.is_available()
    else:
        usar_pin_memory = pin_memory

    usar_persistent_workers = num_workers > 0
    gerador = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        ds_treino,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=usar_pin_memory,
        persistent_workers=usar_persistent_workers,
        generator=gerador,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=usar_pin_memory,
        persistent_workers=usar_persistent_workers,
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
    """Retorna o DataLoader oficial de teste (10.000 imagens)."""
    if batch_size < 1:
        raise ValueError(f"batch_size deve ser >= 1; recebido {batch_size}.")
    if num_workers < 0:
        raise ValueError(f"num_workers deve ser >= 0; recebido {num_workers}.")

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

    if pin_memory is None:
        usar_pin_memory = torch.cuda.is_available()
    else:
        usar_pin_memory = pin_memory

    return DataLoader(
        dataset_teste,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=usar_pin_memory,
        persistent_workers=num_workers > 0,
    )
