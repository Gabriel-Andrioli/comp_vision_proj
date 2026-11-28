"""Fábricas de camadas, hiperparâmetros e utilitários de treino."""

from __future__ import annotations

import platform
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LRScheduler,
    ReduceLROnPlateau,
    StepLR,
)


def criar_ativacao(nome: str) -> nn.Module:
    """Cria uma camada de ativação pelo nome."""
    chave = nome.strip().lower()

    # Evita inplace em residuais
    if chave == "relu":
        return nn.ReLU()
    if chave == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.1)
    if chave == "elu":
        return nn.ELU()
    if chave == "gelu":
        return nn.GELU()
    if chave == "silu":
        return nn.SiLU()

    raise ValueError(
        f"Função de ativação '{nome}' inválida. Opções: elu, gelu, leaky_relu, relu, silu."
    )


def criar_pooling(tipo: str, kernel_size: int = 2, stride: int = 2) -> nn.Module:
    """Cria uma camada de pooling espacial."""
    chave = tipo.strip().lower()

    if chave == "max":
        return nn.MaxPool2d(kernel_size=kernel_size, stride=stride)
    if chave == "avg":
        return nn.AvgPool2d(kernel_size=kernel_size, stride=stride)

    raise ValueError(f"Tipo de pooling '{tipo}' inválido. Opções: avg, max.")


def validar_kernel_impar(kernel_size: int) -> None:
    """Valida se o kernel é positivo e ímpar."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(
            f"kernel_size deve ser inteiro positivo ímpar (ex.: 3, 5, 7); recebido {kernel_size}."
        )


def validar_probabilidade_dropout(valor: float, nome: str) -> None:
    """Valida se a taxa de dropout está em [0.0, 1.0)."""
    if not (0.0 <= valor < 1.0):
        raise ValueError(f"{nome} deve estar no intervalo [0.0, 1.0); recebido {valor}.")


def calcular_dim_saida(modulo: nn.Module, in_channels: int, input_size: int) -> int:
    """Calcula o tamanho achatado de saída sem alterar BatchNorm."""
    estava_treinando = modulo.training
    modulo.eval()
    try:
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, input_size, input_size)
            saida = modulo(dummy)
            return int(saida.flatten(start_dim=1).shape[1])
    finally:
        modulo.train(estava_treinando)


@dataclass
class ConfigTreinamento:
    """Hiperparâmetros centralizados do treinamento."""

    # Perda
    funcao_perda: str = "cross_entropy"
    label_smoothing: float = 0.0

    # Otimizador
    otimizador: str = "adam"
    taxa_aprendizado: float = 1e-3
    taxa_aprendizado_backbone: float | None = None
    weight_decay: float = 1e-4
    momentum: float = 0.9
    nesterov: bool = True

    # Treino
    tamanho_batch: int = 64
    num_epocas: int = 30
    usar_amp: bool = False

    # Scheduler
    scheduler: str | None = "cosine"
    step_size: int = 10
    gamma: float = 0.5
    plateau_patience: int = 5

    # Seed
    seed: int = 42


def criar_funcao_perda(config: ConfigTreinamento) -> nn.Module:
    """Cria a função de perda configurada."""
    if not (0.0 <= config.label_smoothing < 1.0):
        raise ValueError(
            f"label_smoothing deve estar em [0.0, 1.0); recebido {config.label_smoothing}."
        )

    chave = config.funcao_perda.strip().lower()
    if chave == "cross_entropy":
        return nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)

    if chave == "cross_entropy_label_smoothing":
        if config.label_smoothing > 0.0:
            smoothing = config.label_smoothing
        else:
            smoothing = 0.1
        return nn.CrossEntropyLoss(label_smoothing=smoothing)

    raise ValueError(
        f"Função de perda '{config.funcao_perda}' inválida. "
        "Opções: cross_entropy, cross_entropy_label_smoothing."
    )


def _montar_grupos_parametros(
    modelo: nn.Module,
    config: ConfigTreinamento,
) -> list[dict[str, Any]]:
    """Monta grupos de parâmetros com suporte a LR diferencial no backbone."""
    if (
        config.taxa_aprendizado_backbone is not None
        and hasattr(modelo, "grupos_parametros_otimizador")
    ):
        params_cabeca, params_backbone = modelo.grupos_parametros_otimizador()
        grupos: list[dict[str, Any]] = []
        if params_cabeca:
            grupos.append({"params": params_cabeca, "lr": config.taxa_aprendizado})
        if params_backbone:
            grupos.append({"params": params_backbone, "lr": config.taxa_aprendizado_backbone})
        if grupos:
            return grupos

    parametros = [param for param in modelo.parameters() if param.requires_grad]
    if not parametros:
        raise ValueError("O modelo não possui parâmetros treináveis (requires_grad=True).")
    return [{"params": parametros, "lr": config.taxa_aprendizado}]


def criar_otimizador(modelo: nn.Module, config: ConfigTreinamento) -> Optimizer:
    """Cria o otimizador para os parâmetros treináveis do modelo."""
    grupos = _montar_grupos_parametros(modelo, config)

    chave = config.otimizador.strip().lower()
    if chave == "adam":
        return torch.optim.Adam(
            grupos,
            lr=config.taxa_aprendizado,
            weight_decay=config.weight_decay,
        )
    if chave == "adamw":
        return torch.optim.AdamW(
            grupos,
            lr=config.taxa_aprendizado,
            weight_decay=config.weight_decay,
        )
    if chave == "sgd":
        usar_nesterov = config.nesterov and config.momentum > 0.0
        return torch.optim.SGD(
            grupos,
            lr=config.taxa_aprendizado,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
            nesterov=usar_nesterov,
        )
    if chave == "rmsprop":
        return torch.optim.RMSprop(
            grupos,
            lr=config.taxa_aprendizado,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )

    raise ValueError(
        f"Otimizador '{config.otimizador}' inválido. Opções: adam, adamw, sgd, rmsprop."
    )


def criar_scheduler(
    otimizador: Optimizer,
    config: ConfigTreinamento,
) -> LRScheduler | ReduceLROnPlateau | None:
    """Cria o scheduler de taxa de aprendizado."""
    if config.scheduler is None:
        return None

    chave = config.scheduler.strip().lower()
    if chave in {"", "none"}:
        return None
    if chave == "step":
        return StepLR(otimizador, step_size=config.step_size, gamma=config.gamma)
    if chave == "plateau":
        return ReduceLROnPlateau(
            otimizador,
            mode="min",
            factor=config.gamma,
            patience=config.plateau_patience,
        )
    if chave == "cosine":
        return CosineAnnealingLR(otimizador, T_max=config.num_epocas)

    raise ValueError(
        f"Scheduler '{config.scheduler}' inválido. Opções: None, step, plateau, cosine."
    )


def criar_componentes_treinamento(
    modelo: nn.Module,
    config: ConfigTreinamento | None = None,
) -> tuple[nn.Module, Optimizer, LRScheduler | ReduceLROnPlateau | None]:
    """Retorna perda, otimizador e scheduler prontos para treino."""
    if config is None:
        cfg = ConfigTreinamento()
    else:
        cfg = config

    criterio = criar_funcao_perda(cfg)
    otimizador = criar_otimizador(modelo, cfg)
    scheduler = criar_scheduler(otimizador, cfg)
    return criterio, otimizador, scheduler


def contar_parametros(modelo: nn.Module) -> dict[str, int]:
    """Conta parâmetros totais, treináveis e congelados."""
    total = 0
    treinaveis = 0
    for param in modelo.parameters():
        quantidade = param.numel()
        total += quantidade
        if param.requires_grad:
            treinaveis += quantidade

    return {
        "total": total,
        "treinaveis": treinaveis,
        "congelados": total - treinaveis,
    }


def descrever_modelo(modelo: nn.Module, nome: str = "") -> str:
    """Retorna resumo textual com total de parâmetros do modelo."""
    contagem = contar_parametros(modelo)
    if nome:
        titulo = nome
    else:
        titulo = modelo.__class__.__name__

    return (
        f"{titulo} ({modelo.__class__.__name__}) | "
        f"Total: {contagem['total']:,} | "
        f"Treináveis: {contagem['treinaveis']:,} | "
        f"Congelados: {contagem['congelados']:,}"
    )


def definir_seed(seed: int) -> None:
    """Fixa as seeds de Python, NumPy e PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def selecionar_dispositivo(dispositivo: str = "auto") -> torch.device:
    """Seleciona o dispositivo de execução (CPU ou CUDA)."""
    chave = dispositivo.strip().lower()
    if chave == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    if chave == "cpu":
        return torch.device("cpu")

    if chave == "cuda" or chave.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise ValueError(
                f"Dispositivo '{dispositivo}' solicitado, mas CUDA não está disponível."
            )
        return torch.device(chave)

    raise ValueError(
        f"Dispositivo '{dispositivo}' inválido. Opções: 'auto', 'cpu', 'cuda' ou 'cuda:<id>'."
    )


def obter_info_ambiente(dispositivo: torch.device) -> dict[str, Any]:
    """Coleta metadados de hardware e software para reprodutibilidade."""
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "sistema": platform.platform(),
        "pytorch": torch.__version__,
        "torchvision": torchvision.__version__,
        "dispositivo": str(dispositivo),
        "cuda_disponivel": torch.cuda.is_available(),
    }
    if dispositivo.type == "cuda" and torch.cuda.is_available():
        idx = dispositivo.index if dispositivo.index is not None else torch.cuda.current_device()
        info["gpu_nome"] = torch.cuda.get_device_name(idx)
        info["cuda_versao"] = torch.version.cuda
    return info
