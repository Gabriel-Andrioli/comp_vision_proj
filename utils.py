"""Fábricas de componentes arquiteturais, hiperparâmetros e utilitários de treino.

Módulo auxiliar para o trabalho prático de Visão Computacional (UFJF / CIFAR-10).
Centraliza todas as funções ``criar_*``, validações compartilhadas, a configuração
de treinamento (``ConfigTreinamento``) e funções de inspeção de parâmetros.

Procure pelos comentários marcados com ``# [ONDE VARIAR: ...]`` para localizar os
pontos de variação experimental de ativações, pooling, perda, otimizadores e
schedulers de taxa de aprendizado.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LRScheduler,
    ReduceLROnPlateau,
    StepLR,
)


# =============================================================================
# FÁBRICAS DE COMPONENTES ARQUITETURAIS
# =============================================================================


def criar_ativacao(nome: str) -> nn.Module:
    """Instancia uma camada de função de ativação a partir do seu nome.

    # [ONDE VARIAR: função de ativação]
    Opções disponíveis atualmente:
        - ``"relu"``: padrão clássico, rápida e estável (baseline).
        - ``"leaky_relu"``: evita neurônios mortos mantendo gradiente negativo (0.1).
        - ``"elu"``: média de ativações mais próxima de zero.
        - ``"gelu"``: transição suave usada em arquiteturas modernas.
        - ``"silu"``: (Swish) ativação suave não-monotônica muito usada em CNNs atuais.

    Para testar uma nova ativação (ex.: ``"mish"`` ou ``"prelu"``), basta
    adicioná-la ao dicionário ``ativacoes`` abaixo.
    """
    chave = nome.strip().lower()
    # Nota: evitar inplace=True para não causar erros de autograd em conexões residuais.
    ativacoes: dict[str, type[nn.Module] | tuple[type[nn.Module], dict[str, float]]] = {
        "relu": nn.ReLU,
        "leaky_relu": (nn.LeakyReLU, {"negative_slope": 0.1}),
        "elu": nn.ELU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
    }
    if chave not in ativacoes:
        opcoes = ", ".join(sorted(ativacoes))
        raise ValueError(f"Função de ativação '{nome}' inválida. Opções: {opcoes}.")

    spec = ativacoes[chave]
    if isinstance(spec, tuple):
        classe, kwargs = spec
        return classe(**kwargs)
    return spec()


def criar_pooling(tipo: str, kernel_size: int = 2, stride: int = 2) -> nn.Module:
    """Instancia uma camada de redução espacial (pooling).

    # [ONDE VARIAR: estratégia de pooling]
    Opções disponíveis:
        - ``"max"``: MaxPooling (preserva ativações mais fortes; padrão em CNNs).
        - ``"avg"``: AveragePooling (suaviza o mapa de características).

    Para variar o fator de redução ou experimentar outros tipos (ex.: LpPool2d),
    altere ou estenda o mapeamento abaixo.
    """
    chave = tipo.strip().lower()
    poolings: dict[str, type[nn.Module]] = {
        "max": nn.MaxPool2d,
        "avg": nn.AvgPool2d,
    }
    if chave not in poolings:
        opcoes = ", ".join(sorted(poolings))
        raise ValueError(f"Tipo de pooling '{tipo}' inválido. Opções: {opcoes}.")
    return poolings[chave](kernel_size=kernel_size, stride=stride)


# =============================================================================
# VALIDAÇÕES E UTILITÁRIOS DE DIMENSÃO PARA AS ARQUITETURAS
# =============================================================================


def validar_kernel_impar(kernel_size: int) -> None:
    """Garante kernel positivo e ímpar para manter dimensão espacial com padding simétrico."""
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(
            f"kernel_size deve ser inteiro positivo ímpar (ex.: 3, 5, 7); recebido {kernel_size}."
        )


def validar_probabilidade_dropout(valor: float, nome: str) -> None:
    """Valida que a taxa de dropout está no intervalo [0.0, 1.0)."""
    if not (0.0 <= valor < 1.0):
        raise ValueError(f"{nome} deve estar no intervalo [0.0, 1.0); recebido {valor}.")


def calcular_dim_saida(modulo: nn.Module, in_channels: int, input_size: int) -> int:
    """Calcula a dimensão achatada na saída do extrator sem alterar estatísticas de BatchNorm."""
    estava_treinando = modulo.training
    modulo.eval()
    try:
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, input_size, input_size)
            saida = modulo(dummy)
            return int(saida.flatten(start_dim=1).shape[1])
    finally:
        modulo.train(estava_treinando)


# =============================================================================
# HIPERPARÂMETROS E FÁBRICAS DE TREINAMENTO (PERDA, OTIMIZADOR, SCHEDULER)
# =============================================================================


@dataclass
class ConfigTreinamento:
    """Centraliza os hiperparâmetros de treinamento para manter comparação justa.

    Conforme o enunciado do trabalho (Etapa 1.1), os hiperparâmetros devem ser
    definidos antes dos experimentos comparativos e mantidos constantes entre
    variações arquiteturais sempre que possível (ou justificados no relatório).
    """

    # [ONDE VARIAR: função de perda ("cross_entropy" ou "cross_entropy_label_smoothing")]
    funcao_perda: str = "cross_entropy"
    # [ONDE VARIAR: suavização de rótulos em CrossEntropyLoss (ex.: 0.0 ou 0.1)]
    label_smoothing: float = 0.0

    # [ONDE VARIAR: otimizador ("adam", "adamw", "sgd", "rmsprop")]
    otimizador: str = "adam"
    # [ONDE VARIAR: taxa de aprendizado inicial (ex.: 1e-3 para Adam/AdamW, 1e-2 para SGD)]
    taxa_aprendizado: float = 1e-3
    # [ONDE VARIAR: regularização L2 / weight decay (ex.: 0.0, 1e-4, 5e-4)]
    weight_decay: float = 1e-4
    # [ONDE VARIAR: parâmetros específicos de SGD (momentum e Nesterov)]
    momentum: float = 0.9
    nesterov: bool = True

    # [ONDE VARIAR: tamanho do batch e número de épocas]
    tamanho_batch: int = 64
    num_epocas: int = 30

    # [ONDE VARIAR: estratégia de redução da taxa de aprendizado (None, "step", "plateau", "cosine")]
    scheduler: str | None = "cosine"
    # [ONDE VARIAR: hiperparâmetros dos schedulers]
    step_size: int = 10
    gamma: float = 0.5
    plateau_patience: int = 5

    # [ONDE VARIAR: semente para reprodutibilidade dos experimentos]
    seed: int = 42


def criar_funcao_perda(config: ConfigTreinamento) -> nn.Module:
    """Cria a função de perda a partir de ``ConfigTreinamento``.

    # [ONDE VARIAR: função de perda]
    Opções:
        - ``"cross_entropy"``: entropia cruzada padrão para classificação multiclasse.
        - ``"cross_entropy_label_smoothing"``: aplica suavização (padrão 0.1 se
          ``config.label_smoothing == 0.0``) para reduzir excesso de confiança.
    """
    if not (0.0 <= config.label_smoothing < 1.0):
        raise ValueError(
            f"label_smoothing deve estar em [0.0, 1.0); recebido {config.label_smoothing}."
        )

    chave = config.funcao_perda.strip().lower()
    if chave == "cross_entropy":
        return nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    if chave == "cross_entropy_label_smoothing":
        smoothing = config.label_smoothing if config.label_smoothing > 0.0 else 0.1
        return nn.CrossEntropyLoss(label_smoothing=smoothing)

    raise ValueError(
        f"Função de perda '{config.funcao_perda}' inválida. "
        "Opções: cross_entropy, cross_entropy_label_smoothing."
    )


def criar_otimizador(modelo: nn.Module, config: ConfigTreinamento) -> Optimizer:
    """Cria o otimizador apenas com parâmetros treináveis (``requires_grad=True``).

    # [ONDE VARIAR: algoritmo otimizador e seus hiperparâmetros]
    Opções disponíveis:
        - ``"adam"``: convergência rápida e estável na maioria das CNNs.
        - ``"adamw"``: Adam com weight decay desacoplado (recomendado com L2 > 0).
        - ``"sgd"``: SGD com momentum (e Nesterov opcional); costuma generalizar muito bem.
        - ``"rmsprop"``: alternativa adaptativa clássica.
    """
    parametros = [p for p in modelo.parameters() if p.requires_grad]
    if not parametros:
        raise ValueError("O modelo não possui parâmetros treináveis (requires_grad=True).")

    chave = config.otimizador.strip().lower()
    if chave == "adam":
        return torch.optim.Adam(
            parametros,
            lr=config.taxa_aprendizado,
            weight_decay=config.weight_decay,
        )
    if chave == "adamw":
        return torch.optim.AdamW(
            parametros,
            lr=config.taxa_aprendizado,
            weight_decay=config.weight_decay,
        )
    if chave == "sgd":
        usar_nesterov = config.nesterov and config.momentum > 0.0
        return torch.optim.SGD(
            parametros,
            lr=config.taxa_aprendizado,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
            nesterov=usar_nesterov,
        )
    if chave == "rmsprop":
        return torch.optim.RMSprop(
            parametros,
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
    """Cria a estratégia de redução da taxa de aprendizado (Learning Rate Scheduler).

    # [ONDE VARIAR: scheduler de taxa de aprendizado]
    Opções disponíveis:
        - ``None`` / ``"none"``: taxa de aprendizado fixa.
        - ``"step"``: reduz a LR por ``gamma`` a cada ``step_size`` épocas (StepLR).
        - ``"plateau"``: reduz a LR quando a perda de validação estagnar (requer
          chamar ``scheduler.step(val_loss)`` ao fim de cada época).
        - ``"cosine"``: decaimento suave em cosseno até o fim de ``num_epocas``.
    """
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
    """Retorna ``(criterio_perda, otimizador, scheduler)`` prontos para o loop de treino."""
    cfg = config or ConfigTreinamento()
    criterio = criar_funcao_perda(cfg)
    otimizador = criar_otimizador(modelo, cfg)
    scheduler = criar_scheduler(otimizador, cfg)
    return criterio, otimizador, scheduler


# =============================================================================
# UTILITÁRIOS DE INSPEÇÃO PARA O RELATÓRIO
# =============================================================================


def contar_parametros(modelo: nn.Module) -> dict[str, int]:
    """Conta parâmetros totais, treináveis e congelados do modelo."""
    total = sum(p.numel() for p in modelo.parameters())
    treinaveis = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return {
        "total": total,
        "treinaveis": treinaveis,
        "congelados": total - treinaveis,
    }


def descrever_modelo(modelo: nn.Module, nome: str = "") -> str:
    """Gera resumo curto com nome da classe e contagem de parâmetros."""
    contagem = contar_parametros(modelo)
    titulo = nome or modelo.__class__.__name__
    return (
        f"{titulo} ({modelo.__class__.__name__}) | "
        f"Total: {contagem['total']:,} | "
        f"Treináveis: {contagem['treinaveis']:,} | "
        f"Congelados: {contagem['congelados']:,}"
    )


def definir_seed(seed: int) -> None:
    """Fixa as sementes de Python, NumPy e PyTorch para reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def selecionar_dispositivo(dispositivo: str = "auto") -> torch.device:
    """Seleciona ``cuda`` (quando disponível) ou ``cpu`` conforme preferência."""
    chave = dispositivo.strip().lower()
    if chave == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
