"""Arquiteturas de CNN própria para classificação no CIFAR-10."""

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


class CNNBaseline(nn.Module):
    """CNN baseline de referência para o CIFAR-10."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        input_size: int = 32,
        canais: Sequence[int] = (32, 64, 128),
        kernel_size: int = 3,
        ativacao: str = "relu",
        tipo_pooling: str = "max",
        usar_batch_norm: bool = False,
        dropout: float = 0.0,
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

        # Extrator convolucional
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

            if dim_espacial >= 2:
                camadas_features.append(criar_pooling(tipo_pooling, kernel_size=2, stride=2))
                dim_espacial //= 2

            canal_atual = out_channels

        self.features = nn.Sequential(*camadas_features)
        flatten_dim = calcular_dim_saida(self.features, in_channels, input_size)
        self.classifier = self._criar_classificador(
            flatten_dim=flatten_dim,
            fc_hidden=fc_hidden,
            num_classes=num_classes,
            ativacao=ativacao,
            dropout=dropout,
        )

    def _criar_classificador(
        self,
        flatten_dim: int,
        fc_hidden: int | None,
        num_classes: int,
        ativacao: str,
        dropout: float,
    ) -> nn.Sequential:
        """Monta a cabeça densa da baseline."""
        camadas: list[nn.Module] = [nn.Flatten()]

        if fc_hidden is not None and fc_hidden > 0:
            camadas.append(nn.Linear(flatten_dim, fc_hidden))
            camadas.append(criar_ativacao(ativacao))
            if dropout > 0.0:
                camadas.append(nn.Dropout(p=dropout))
            dim_entrada_saida = fc_hidden
        else:
            if dropout > 0.0:
                camadas.append(nn.Dropout(p=dropout))
            dim_entrada_saida = flatten_dim

        camadas.append(nn.Linear(dim_entrada_saida, num_classes))
        return nn.Sequential(*camadas)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Retorna logits de classificação."""
        x = self.features(x)
        return self.classifier(x)


class BlocoConvolucional(nn.Module):
    """Estágio convolucional configurável com atalho residual opcional."""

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

        camadas_conv: list[nn.Module] = []
        for idx in range(num_convs):
            if idx == 0:
                c_in = in_channels
            else:
                c_in = out_channels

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

            # Última ativação ocorre após a soma residual
            if idx < num_convs - 1:
                camadas_conv.append(criar_ativacao(ativacao))

        self.conv_seq = nn.Sequential(*camadas_conv)
        self.shortcut = self._criar_atalho(
            in_channels=in_channels,
            out_channels=out_channels,
            usar_residual=usar_residual,
            usar_batch_norm=usar_batch_norm,
            usar_bias_conv=usar_bias_conv,
        )
        self.ativacao_final = criar_ativacao(ativacao)

        if aplicar_pooling:
            self.pool: nn.Module = criar_pooling(tipo_pooling, kernel_size=2, stride=2)
        else:
            self.pool = nn.Identity()

        if dropout_conv > 0.0:
            self.drop: nn.Module = nn.Dropout2d(p=dropout_conv)
        else:
            self.drop = nn.Identity()

    def _criar_atalho(
        self,
        in_channels: int,
        out_channels: int,
        usar_residual: bool,
        usar_batch_norm: bool,
        usar_bias_conv: bool,
    ) -> nn.Module | None:
        """Cria atalho identidade ou projeção 1x1 para conexão residual."""
        if not usar_residual:
            return None
        if in_channels == out_channels:
            return nn.Identity()

        atalho: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=usar_bias_conv)
        ]
        if usar_batch_norm:
            atalho.append(nn.BatchNorm2d(out_channels))
        return nn.Sequential(*atalho)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Executa o bloco com soma residual, pooling e dropout."""
        saida = self.conv_seq(x)
        if self.shortcut is not None:
            saida = saida + self.shortcut(x)
        saida = self.ativacao_final(saida)
        saida = self.pool(saida)
        return self.drop(saida)


class CNNProposta(nn.Module):
    """CNN modular configurável para ablações no CIFAR-10."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 10,
        input_size: int = 32,
        canais: Sequence[int] = (64, 128, 256),
        convs_por_bloco: int = 2,
        kernel_size: int = 3,
        ativacao: str = "relu",
        tipo_pooling: str = "max",
        usar_batch_norm: bool = True,
        usar_residual: bool = True,
        dropout_conv: float = 0.1,
        usar_global_avg_pool: bool = True,
        fc_dims: Sequence[int] = (128,),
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

        # Blocos convolucionais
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

        if usar_global_avg_pool:
            self.head_pool: nn.Module = nn.AdaptiveAvgPool2d((1, 1))
        else:
            self.head_pool = nn.Identity()

        dim_entrada_clf = calcular_dim_saida(
            nn.Sequential(self.features, self.head_pool),
            in_channels,
            input_size,
        )

        self.classifier = self._criar_classificador(
            dim_entrada=dim_entrada_clf,
            fc_dims=fc_dims,
            num_classes=num_classes,
            ativacao=ativacao,
            dropout_fc=dropout_fc,
        )
        self._inicializar_pesos(ativacao)

    def _criar_classificador(
        self,
        dim_entrada: int,
        fc_dims: Sequence[int],
        num_classes: int,
        ativacao: str,
        dropout_fc: float,
    ) -> nn.Sequential:
        """Monta a cabeça classificadora densa."""
        camadas: list[nn.Module] = [nn.Flatten()]
        dim_atual = dim_entrada

        for hidden_dim in fc_dims:
            camadas.append(nn.Linear(dim_atual, hidden_dim))
            camadas.append(criar_ativacao(ativacao))
            if dropout_fc > 0.0:
                camadas.append(nn.Dropout(p=dropout_fc))
            dim_atual = hidden_dim

        if not fc_dims and dropout_fc > 0.0:
            camadas.append(nn.Dropout(p=dropout_fc))

        camadas.append(nn.Linear(dim_atual, num_classes))
        return nn.Sequential(*camadas)

    def _inicializar_pesos(self, ativacao: str) -> None:
        """Aplica inicialização de Kaiming Normal."""
        if ativacao.strip().lower() == "leaky_relu":
            nonlinearity = "leaky_relu"
        else:
            nonlinearity = "relu"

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
        """Retorna logits de classificação."""
        x = self.features(x)
        x = self.head_pool(x)
        return self.classifier(x)
