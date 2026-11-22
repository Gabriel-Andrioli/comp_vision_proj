"""Definição das classes de arquiteturas de CNN própria (Etapa 1.1).

Módulo desenvolvido para o trabalho prático de Visão Computacional (UFJF) sobre
classificação de imagens no dataset CIFAR-10 (entradas RGB 32x32, 10 classes).

Classes disponíveis:
    - ``CNNBaseline``: arquitetura simples de referência para estabelecer o
      desempenho inicial e servir de base de comparação para as ablações.
    - ``BlocoConvolucional``: estágio modular reutilizado pela CNN proposta.
    - ``CNNProposta``: arquitetura modular e configurável para realizar
      experimentos controlados variando uma característica arquitetural por vez
      (profundidade, número de filtros, tamanho de kernel, função de ativação,
      pooling, Batch Normalization, Dropout, camadas densas e conexões residuais).

As fábricas ``criar_*``, validações, configuração de treinamento e utilitários
estão em ``utils.py``; o ponto de entrada executável está em ``main.py``.
Procure pelos comentários marcados com ``# [ONDE VARIAR: ...]`` para localizar
rapidamente os pontos de modificação experimental.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from utils import (
    calcular_dim_saida,
    criar_ativacao,
    criar_pooling,
    validar_kernel_impar,
    validar_probabilidade_dropout,
)


# =============================================================================
# MODELO BASELINE (REFERÊNCIA DO TRABALHO)
# =============================================================================


class CNNBaseline(nn.Module):
    """CNN baseline simples para classificação no CIFAR-10 (32x32x3 -> 10 classes).

    Arquitetura padrão (configuração de referência antes das modificações):
        - Bloco 1: Conv2d(3 -> 32, k=3, p=1) -> ReLU -> MaxPool2d(2, 2)   [32 x 16 x 16]
        - Bloco 2: Conv2d(32 -> 64, k=3, p=1) -> ReLU -> MaxPool2d(2, 2)  [64 x 8 x 8]
        - Bloco 3: Conv2d(64 -> 128, k=3, p=1) -> ReLU -> MaxPool2d(2, 2) [128 x 4 x 4]
        - Classificador: Flatten(2048) -> Linear(2048 -> 256) -> ReLU -> Linear(256 -> 10)

    Os parâmetros do construtor expõem os pontos principais para comparação direta
    sem precisar duplicar a classe, mas mantendo a configuração padrão fixa como
    referência inicial do relatório.

    Nota: a rede retorna *logits* brutos (sem Softmax final), pois
    ``nn.CrossEntropyLoss`` aplica LogSoftmax internamente.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        input_size: int = 32,
        # [ONDE VARIAR: profundidade (nº de blocos) e largura (nº de filtros por camada)]
        canais: Sequence[int] = (32, 64, 128),
        # [ONDE VARIAR: tamanho do kernel convolucional (ímpar: 3, 5, 7)]
        kernel_size: int = 3,
        # [ONDE VARIAR: função de ativação ("relu", "leaky_relu", "elu", "gelu", "silu")]
        ativacao: str = "relu",
        # [ONDE VARIAR: tipo de pooling ("max" ou "avg")]
        tipo_pooling: str = "max",
        # [ONDE VARIAR: normalização e regularização (desligadas na baseline pura)]
        usar_batch_norm: bool = False,
        dropout: float = 0.0,
        # [ONDE VARIAR: neurônios da camada totalmente conectada oculta (None ou 0 remove a oculta)]
        fc_hidden: int | None = 256,
    ) -> None:
        super().__init__()

        if in_channels < 1 or num_classes < 1 or input_size < 1:
            raise ValueError("in_channels, num_classes e input_size devem ser >= 1.")
        if not canais or any(c <= 0 for c in canais):
            raise ValueError("canais deve conter ao menos um inteiro positivo.")
        validar_kernel_impar(kernel_size)
        validar_probabilidade_dropout(dropout, "dropout")
        if fc_hidden is not None and fc_hidden < 0:
            raise ValueError(f"fc_hidden deve ser >= 0 ou None; recebido {fc_hidden}.")

        self.config = {
            "in_channels": in_channels,
            "num_classes": num_classes,
            "input_size": input_size,
            "canais": tuple(canais),
            "kernel_size": kernel_size,
            "ativacao": ativacao,
            "tipo_pooling": tipo_pooling,
            "usar_batch_norm": usar_batch_norm,
            "dropout": dropout,
            "fc_hidden": fc_hidden,
        }

        padding = kernel_size // 2
        usar_bias_conv = not usar_batch_norm

        # [ONDE VARIAR: extrator de características convolucional da baseline]
        camadas_features: list[nn.Module] = []
        canal_atual = in_channels
        dim_espacial = input_size

        for out_channels in canais:
            camadas_features.append(
                nn.Conv2d(
                    canal_atual,
                    out_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    bias=usar_bias_conv,
                )
            )
            if usar_batch_norm:
                camadas_features.append(nn.BatchNorm2d(out_channels))
            camadas_features.append(criar_ativacao(ativacao))

            # Evita reduzir a resolução abaixo de 1x1 quando o usuário testar redes muito fundas.
            if dim_espacial >= 2:
                camadas_features.append(criar_pooling(tipo_pooling, kernel_size=2, stride=2))
                dim_espacial //= 2

            canal_atual = out_channels

        self.features = nn.Sequential(*camadas_features)
        flatten_dim = calcular_dim_saida(self.features, in_channels, input_size)

        # [ONDE VARIAR: cabeça classificadora totalmente conectada da baseline]
        camadas_clf: list[nn.Module] = [nn.Flatten()]
        if fc_hidden is not None and fc_hidden > 0:
            camadas_clf.append(nn.Linear(flatten_dim, fc_hidden))
            camadas_clf.append(criar_ativacao(ativacao))
            if dropout > 0.0:
                camadas_clf.append(nn.Dropout(p=dropout))
            dim_entrada_saida = fc_hidden
        else:
            if dropout > 0.0:
                camadas_clf.append(nn.Dropout(p=dropout))
            dim_entrada_saida = flatten_dim

        camadas_clf.append(nn.Linear(dim_entrada_saida, num_classes))
        self.classifier = nn.Sequential(*camadas_clf)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Executa a passagem direta retornando logits de dimensão (batch, num_classes)."""
        x = self.features(x)
        return self.classifier(x)


# =============================================================================
# BLOCO MODULAR E MODELO PROPOSTO (EXPERIMENTAÇÃO ARQUITETURAL)
# =============================================================================


class BlocoConvolucional(nn.Module):
    """Estágio convolucional configurável com suporte a múltiplas convs, BN e atalho residual.

    Permite variar isoladamente em cada estágio:
        - quantidade de convoluções empilhadas (``num_convs``);
        - tamanho do kernel (``kernel_size``);
        - presença de Batch Normalization (``usar_batch_norm``);
        - presença de conexão residual / skip connection (``usar_residual``);
        - função de ativação (``ativacao``), pooling e dropout espacial.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_convs: int = 2,
        kernel_size: int = 3,
        ativacao: str = "relu",
        usar_batch_norm: bool = True,
        usar_residual: bool = True,
        tipo_pooling: str = "max",
        aplicar_pooling: bool = True,
        dropout_conv: float = 0.0,
    ) -> None:
        super().__init__()

        if num_convs < 1:
            raise ValueError(f"num_convs deve ser >= 1; recebido {num_convs}.")
        validar_kernel_impar(kernel_size)
        validar_probabilidade_dropout(dropout_conv, "dropout_conv")

        padding = kernel_size // 2
        usar_bias_conv = not usar_batch_norm

        # [ONDE VARIAR: sequência interna de camadas Conv -> (BN) -> Ativação do bloco]
        camadas_conv: list[nn.Module] = []
        for idx in range(num_convs):
            c_in = in_channels if idx == 0 else out_channels
            camadas_conv.append(
                nn.Conv2d(
                    c_in,
                    out_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    bias=usar_bias_conv,
                )
            )
            if usar_batch_norm:
                camadas_conv.append(nn.BatchNorm2d(out_channels))
            # A última ativação ocorre após a soma residual (quando habilitada).
            if idx < num_convs - 1:
                camadas_conv.append(criar_ativacao(ativacao))

        self.conv_seq = nn.Sequential(*camadas_conv)

        # [ONDE VARIAR: conexão residual (atalho identidade ou projeção 1x1)]
        self.shortcut: nn.Module | None
        if usar_residual:
            if in_channels != out_channels:
                atalho: list[nn.Module] = [
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=1,
                        bias=usar_bias_conv,
                    )
                ]
                if usar_batch_norm:
                    atalho.append(nn.BatchNorm2d(out_channels))
                self.shortcut = nn.Sequential(*atalho)
            else:
                self.shortcut = nn.Identity()
        else:
            self.shortcut = None

        self.ativacao_final = criar_ativacao(ativacao)
        self.pool: nn.Module = (
            criar_pooling(tipo_pooling, kernel_size=2, stride=2)
            if aplicar_pooling
            else nn.Identity()
        )
        self.drop: nn.Module = (
            nn.Dropout2d(p=dropout_conv) if dropout_conv > 0.0 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Aplica o bloco convolucional, soma o atalho residual (se ativo), ativa, reduz e regulariza."""
        saida = self.conv_seq(x)
        if self.shortcut is not None:
            saida = saida + self.shortcut(x)
        saida = self.ativacao_final(saida)
        saida = self.pool(saida)
        return self.drop(saida)


class CNNProposta(nn.Module):
    """CNN própria proposta e parametrizada para estudos experimentais no CIFAR-10.

    Em relação à ``CNNBaseline``, a configuração padrão desta arquitetura incorpora:
        1. Maior capacidade de representação (filtros ``64 -> 128 -> 256`` e
           ``convs_por_bloco=2``, formando blocos estilo VGG/ResNet compactos);
        2. Estabilização do treinamento com ``BatchNorm2d`` e inicialização de
           Kaiming;
        3. Conexões residuais (``usar_residual=True``) para melhorar o fluxo de
           gradientes em redes mais profundas;
        4. Redução de parâmetros e de overfitting na cabeça classificadora via
           ``AdaptiveAvgPool2d((1, 1))`` (Global Average Pooling) e regularização
           por ``Dropout2d``/``Dropout``.

    Como variar para os experimentos controlados do trabalho (alterar um fator por vez):
        - Profundidade / nº de blocos: alterar tamanho da tupla ``canais``
          (ex.: ``(64, 128)`` vs ``(64, 128, 256)`` vs ``(32, 64, 128, 256)``) ou ``convs_por_bloco``.
        - Largura / nº de filtros: alterar valores em ``canais`` (ex.: ``(32, 64, 128)``).
        - Tamanho do kernel: alterar ``kernel_size`` (``3``, ``5``, ``7``).
        - Função de ativação: alterar ``ativacao`` (``"relu"``, ``"leaky_relu"``, ``"elu"``, ``"gelu"``, ``"silu"``).
        - Pooling: alterar ``tipo_pooling`` (``"max"`` vs ``"avg"``) ou ``usar_global_avg_pool``.
        - Batch Normalization: alternar ``usar_batch_norm`` (``True`` vs ``False``).
        - Conexões residuais: alternar ``usar_residual`` (``True`` vs ``False``).
        - Dropout: variar ``dropout_conv`` e ``dropout_fc``.
        - Camadas densas: variar ``fc_dims`` (ex.: ``()``, ``(128,)``, ``(256, 128)``).
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        input_size: int = 32,
        # [ONDE VARIAR: profundidade (nº de estágios) e largura (nº de filtros)]
        canais: Sequence[int] = (64, 128, 256),
        # [ONDE VARIAR: profundidade interna de cada estágio (ex.: 1, 2, 3 convs/bloco)]
        convs_por_bloco: int = 2,
        # [ONDE VARIAR: tamanho do kernel convolucional (ímpar: 3, 5, 7)]
        kernel_size: int = 3,
        # [ONDE VARIAR: função de ativação ("relu", "leaky_relu", "elu", "gelu", "silu")]
        ativacao: str = "relu",
        # [ONDE VARIAR: tipo de pooling entre blocos ("max" ou "avg")]
        tipo_pooling: str = "max",
        # [ONDE VARIAR: inclusão ou remoção de Batch Normalization (True/False)]
        usar_batch_norm: bool = True,
        # [ONDE VARIAR: inclusão ou remoção de conexões residuais (True/False)]
        usar_residual: bool = True,
        # [ONDE VARIAR: Dropout espacial nos blocos convolucionais (ex.: 0.0, 0.1, 0.2)]
        dropout_conv: float = 0.1,
        # [ONDE VARIAR: Global Average Pooling (True) vs Flatten espacial completo (False)]
        usar_global_avg_pool: bool = True,
        # [ONDE VARIAR: número e largura das camadas densas ocultas; () usa apenas Linear final]
        fc_dims: Sequence[int] = (128,),
        # [ONDE VARIAR: Dropout nas camadas totalmente conectadas (ex.: 0.0, 0.3, 0.5)]
        dropout_fc: float = 0.3,
    ) -> None:
        super().__init__()

        if in_channels < 1 or num_classes < 1 or input_size < 1:
            raise ValueError("in_channels, num_classes e input_size devem ser >= 1.")
        if not canais or any(c <= 0 for c in canais):
            raise ValueError("canais deve conter ao menos um inteiro positivo.")
        if convs_por_bloco < 1:
            raise ValueError(f"convs_por_bloco deve ser >= 1; recebido {convs_por_bloco}.")
        validar_kernel_impar(kernel_size)
        validar_probabilidade_dropout(dropout_conv, "dropout_conv")
        validar_probabilidade_dropout(dropout_fc, "dropout_fc")
        if any(dim <= 0 for dim in fc_dims):
            raise ValueError("Todas as dimensões em fc_dims devem ser > 0.")

        self.config = {
            "in_channels": in_channels,
            "num_classes": num_classes,
            "input_size": input_size,
            "canais": tuple(canais),
            "convs_por_bloco": convs_por_bloco,
            "kernel_size": kernel_size,
            "ativacao": ativacao,
            "tipo_pooling": tipo_pooling,
            "usar_batch_norm": usar_batch_norm,
            "usar_residual": usar_residual,
            "dropout_conv": dropout_conv,
            "usar_global_avg_pool": usar_global_avg_pool,
            "fc_dims": tuple(fc_dims),
            "dropout_fc": dropout_fc,
        }

        # [ONDE VARIAR: empilhamento dos estágios convolucionais da arquitetura proposta]
        blocos: list[nn.Module] = []
        canal_atual = in_channels
        dim_espacial = input_size

        for out_channels in canais:
            aplicar_pool = dim_espacial >= 2
            blocos.append(
                BlocoConvolucional(
                    in_channels=canal_atual,
                    out_channels=out_channels,
                    num_convs=convs_por_bloco,
                    kernel_size=kernel_size,
                    ativacao=ativacao,
                    usar_batch_norm=usar_batch_norm,
                    usar_residual=usar_residual,
                    tipo_pooling=tipo_pooling,
                    aplicar_pooling=aplicar_pool,
                    dropout_conv=dropout_conv,
                )
            )
            canal_atual = out_channels
            if aplicar_pool:
                dim_espacial //= 2

        self.features = nn.Sequential(*blocos)

        # [ONDE VARIAR: transição espacial -> vetor (GAP reduz drasticamente os parâmetros da FC)]
        self.head_pool: nn.Module = (
            nn.AdaptiveAvgPool2d((1, 1)) if usar_global_avg_pool else nn.Identity()
        )

        dim_entrada_clf = calcular_dim_saida(
            nn.Sequential(self.features, self.head_pool),
            in_channels,
            input_size,
        )

        # [ONDE VARIAR: estrutura das camadas totalmente conectadas e Dropout da cabeça]
        camadas_clf: list[nn.Module] = [nn.Flatten()]
        dim_atual = dim_entrada_clf

        for hidden_dim in fc_dims:
            camadas_clf.append(nn.Linear(dim_atual, hidden_dim))
            camadas_clf.append(criar_ativacao(ativacao))
            if dropout_fc > 0.0:
                camadas_clf.append(nn.Dropout(p=dropout_fc))
            dim_atual = hidden_dim

        if not fc_dims and dropout_fc > 0.0:
            camadas_clf.append(nn.Dropout(p=dropout_fc))

        camadas_clf.append(nn.Linear(dim_atual, num_classes))
        self.classifier = nn.Sequential(*camadas_clf)

        self._inicializar_pesos(ativacao)

    def _inicializar_pesos(self, ativacao: str) -> None:
        """Inicializa pesos convolucionais/lineares e camadas de normalização.

        # [ONDE VARIAR: estratégia de inicialização de pesos]
        Usa Kaiming Normal (adequada para ReLU e variantes) por padrão; pode ser
        trocada por ``nn.init.xavier_uniform_`` ou ``kaiming_uniform_`` se desejar
        investigar inicialização.
        """
        nonlinearity = "leaky_relu" if ativacao.strip().lower() == "leaky_relu" else "relu"
        for modulo in self.modules():
            if isinstance(modulo, nn.Conv2d):
                nn.init.kaiming_normal_(modulo.weight, mode="fan_out", nonlinearity=nonlinearity)
                if modulo.bias is not None:
                    nn.init.zeros_(modulo.bias)
            elif isinstance(modulo, nn.BatchNorm2d):
                nn.init.ones_(modulo.weight)
                nn.init.zeros_(modulo.bias)
            elif isinstance(modulo, nn.Linear):
                nn.init.kaiming_normal_(modulo.weight, nonlinearity=nonlinearity)
                if modulo.bias is not None:
                    nn.init.zeros_(modulo.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Executa a passagem direta retornando logits de dimensão (batch, num_classes)."""
        x = self.features(x)
        x = self.head_pool(x)
        return self.classifier(x)
