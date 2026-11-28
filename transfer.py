"""Modelos pré-treinados e estratégias de Transfer Learning para o CIFAR-10."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torchvision import models as tv_models

from utils import contar_parametros, validar_probabilidade_dropout

ARQUITETURAS_TRANSFER = (
    "resnet18",
    "resnet50",
    "mobilenet_v2",
    "efficientnet_b0",
    "densenet121",
    "vgg16",
)

ESTRATEGIAS_TRANSFER = (
    "frozen",
    "partial",
    "finetune",
    "scratch",
)

_ESPECIFICACOES: dict[str, dict[str, Any]] = {
    "resnet18": {
        "construtor": tv_models.resnet18,
        "weights": tv_models.ResNet18_Weights.DEFAULT,
        "head_attr": "fc",
        "camadas_congeladas_frozen": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
        "camadas_treinaveis_frozen": ["fc"],
        "camadas_congeladas_partial": ["conv1", "bn1", "layer1", "layer2", "layer3"],
        "camadas_treinaveis_partial": ["layer4", "fc"],
    },
    "resnet50": {
        "construtor": tv_models.resnet50,
        "weights": tv_models.ResNet50_Weights.DEFAULT,
        "head_attr": "fc",
        "camadas_congeladas_frozen": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
        "camadas_treinaveis_frozen": ["fc"],
        "camadas_congeladas_partial": ["conv1", "bn1", "layer1", "layer2", "layer3"],
        "camadas_treinaveis_partial": ["layer4", "fc"],
    },
    "mobilenet_v2": {
        "construtor": tv_models.mobilenet_v2,
        "weights": tv_models.MobileNet_V2_Weights.DEFAULT,
        "head_attr": "classifier",
        "camadas_congeladas_frozen": ["features[0..18]"],
        "camadas_treinaveis_frozen": ["classifier"],
        "camadas_congeladas_partial": ["features[0..13]"],
        "camadas_treinaveis_partial": ["features[14..18]", "classifier"],
    },
    "efficientnet_b0": {
        "construtor": tv_models.efficientnet_b0,
        "weights": tv_models.EfficientNet_B0_Weights.DEFAULT,
        "head_attr": "classifier",
        "camadas_congeladas_frozen": ["features[0..8]"],
        "camadas_treinaveis_frozen": ["classifier"],
        "camadas_congeladas_partial": ["features[0..5]"],
        "camadas_treinaveis_partial": ["features[6..8]", "classifier"],
    },
    "densenet121": {
        "construtor": tv_models.densenet121,
        "weights": tv_models.DenseNet121_Weights.DEFAULT,
        "head_attr": "classifier",
        "camadas_congeladas_frozen": [
            "features.conv0..transition3",
            "features.denseblock4",
            "features.norm5",
        ],
        "camadas_treinaveis_frozen": ["classifier"],
        "camadas_congeladas_partial": ["features.conv0..transition3"],
        "camadas_treinaveis_partial": ["features.denseblock4", "features.norm5", "classifier"],
    },
    "vgg16": {
        "construtor": tv_models.vgg16,
        "weights": tv_models.VGG16_Weights.DEFAULT,
        "head_attr": "classifier",
        "camadas_congeladas_frozen": ["features[0..30]"],
        "camadas_treinaveis_frozen": ["classifier"],
        "camadas_congeladas_partial": ["features[0..23]"],
        "camadas_treinaveis_partial": ["features[24..30]", "classifier"],
    },
}


def eh_modelo_transfer(nome_modelo: str) -> bool:
    """Retorna True se o nome corresponder a uma arquitetura de Transfer Learning."""
    return nome_modelo.strip().lower() in _ESPECIFICACOES


def _definir_requires_grad(modulo: nn.Module, treinavel: bool) -> None:
    """Ativa ou desativa gradientes em todos os parâmetros de um módulo."""
    for param in modulo.parameters():
        param.requires_grad = treinavel


class ModeloTransferLearning(nn.Module):
    """Wrapper para arquiteturas pré-treinadas com controle de congelamento."""

    def __init__(
        self,
        arquitetura: str,
        estrategia: str = "frozen",
        num_classes: int = 10,
        dropout_fc: float | None = None,
        congelar_bn_congelada: bool = True,
    ) -> None:
        super().__init__()

        chave_arq = arquitetura.strip().lower()
        if chave_arq not in _ESPECIFICACOES:
            opcoes = ", ".join(ARQUITETURAS_TRANSFER)
            raise ValueError(f"Arquitetura '{arquitetura}' inválida. Opções: {opcoes}.")

        chave_est = estrategia.strip().lower()
        if chave_est not in ESTRATEGIAS_TRANSFER:
            opcoes = ", ".join(ESTRATEGIAS_TRANSFER)
            raise ValueError(f"Estratégia '{estrategia}' inválida. Opções: {opcoes}.")

        if num_classes < 1:
            raise ValueError(f"num_classes deve ser >= 1; recebido {num_classes}.")
        if dropout_fc is not None:
            validar_probabilidade_dropout(dropout_fc, "dropout_fc")

        spec = _ESPECIFICACOES[chave_arq]
        pre_treinado = chave_est != "scratch"
        weights = spec["weights"] if pre_treinado else None

        self.arquitetura = chave_arq
        self.estrategia = chave_est
        self.pre_treinado = pre_treinado
        self.head_attr: str = spec["head_attr"]
        self.congelar_bn_congelada = congelar_bn_congelada

        self.rede: nn.Module = spec["construtor"](weights=weights)
        dropout_efetivo = self._adaptar_classificador(num_classes, dropout_fc)
        camadas_congeladas, camadas_treinaveis = self._aplicar_estrategia(spec)

        self.config: dict[str, Any] = {
            "arquitetura": self.arquitetura,
            "estrategia": self.estrategia,
            "pre_treinado": self.pre_treinado,
            "weights": str(weights) if weights is not None else None,
            "num_classes": num_classes,
            "dropout_fc": dropout_efetivo,
            "congelar_bn_congelada": self.congelar_bn_congelada,
            "camadas_congeladas": camadas_congeladas,
            "camadas_treinaveis": camadas_treinaveis,
        }

    def _adaptar_classificador(
        self,
        num_classes: int,
        dropout_fc: float | None,
    ) -> float:
        """Substitui a cabeça final de classificação para num_classes."""
        if self.arquitetura in {"resnet18", "resnet50"}:
            in_features = int(self.rede.fc.in_features)
            p_drop = 0.0 if dropout_fc is None else dropout_fc
            if p_drop > 0.0:
                self.rede.fc = nn.Sequential(
                    nn.Dropout(p=p_drop),
                    nn.Linear(in_features, num_classes),
                )
            else:
                self.rede.fc = nn.Linear(in_features, num_classes)
            return p_drop

        if self.arquitetura in {"mobilenet_v2", "efficientnet_b0"}:
            in_features = int(self.rede.classifier[-1].in_features)
            p_drop = 0.2 if dropout_fc is None else dropout_fc
            camadas: list[nn.Module] = []
            if p_drop > 0.0:
                camadas.append(nn.Dropout(p=p_drop))
            camadas.append(nn.Linear(in_features, num_classes))
            self.rede.classifier = nn.Sequential(*camadas)
            return p_drop

        if self.arquitetura == "densenet121":
            in_features = int(self.rede.classifier.in_features)
            p_drop = 0.0 if dropout_fc is None else dropout_fc
            if p_drop > 0.0:
                self.rede.classifier = nn.Sequential(
                    nn.Dropout(p=p_drop),
                    nn.Linear(in_features, num_classes),
                )
            else:
                self.rede.classifier = nn.Linear(in_features, num_classes)
            return p_drop

        if self.arquitetura == "vgg16":
            in_features = int(self.rede.classifier[6].in_features)
            self.rede.classifier[6] = nn.Linear(in_features, num_classes)
            p_drop = 0.5 if dropout_fc is None else dropout_fc
            if dropout_fc is not None:
                self.rede.classifier[2] = nn.Dropout(p=p_drop)
                self.rede.classifier[5] = nn.Dropout(p=p_drop)
            return p_drop

        raise RuntimeError(f"Adaptação não implementada para '{self.arquitetura}'.")

    def _descongelar_blocos_parciais(self) -> None:
        """Descongela os últimos blocos semânticos do backbone para fine-tuning parcial."""
        if self.arquitetura in {"resnet18", "resnet50"}:
            _definir_requires_grad(self.rede.layer4, True)
            return

        if self.arquitetura == "mobilenet_v2":
            for idx in range(14, len(self.rede.features)):
                _definir_requires_grad(self.rede.features[idx], True)
            return

        if self.arquitetura == "efficientnet_b0":
            for idx in range(6, len(self.rede.features)):
                _definir_requires_grad(self.rede.features[idx], True)
            return

        if self.arquitetura == "densenet121":
            _definir_requires_grad(self.rede.features.denseblock4, True)
            _definir_requires_grad(self.rede.features.norm5, True)
            return

        if self.arquitetura == "vgg16":
            for idx in range(24, len(self.rede.features)):
                _definir_requires_grad(self.rede.features[idx], True)
            return

        raise RuntimeError(f"Descongelamento parcial não implementado para '{self.arquitetura}'.")

    def _aplicar_estrategia(self, spec: dict[str, Any]) -> tuple[list[str], list[str]]:
        """Configura requires_grad conforme a estratégia escolhida."""
        cabeca = getattr(self.rede, self.head_attr)

        if self.estrategia == "frozen":
            _definir_requires_grad(self.rede, False)
            _definir_requires_grad(cabeca, True)
            return (
                list(spec["camadas_congeladas_frozen"]),
                list(spec["camadas_treinaveis_frozen"]),
            )

        if self.estrategia == "partial":
            _definir_requires_grad(self.rede, False)
            self._descongelar_blocos_parciais()
            _definir_requires_grad(cabeca, True)
            return (
                list(spec["camadas_congeladas_partial"]),
                list(spec["camadas_treinaveis_partial"]),
            )

        # finetune e scratch deixam toda a rede treinável
        _definir_requires_grad(self.rede, True)
        return [], ["toda a rede"]

    def grupos_parametros_otimizador(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Separa parâmetros treináveis em (cabeça, backbone) para LR diferencial."""
        cabeca = getattr(self.rede, self.head_attr)
        ids_cabeca = {id(p) for p in cabeca.parameters()}

        params_cabeca: list[nn.Parameter] = []
        params_backbone: list[nn.Parameter] = []
        for param in self.rede.parameters():
            if not param.requires_grad:
                continue
            if id(param) in ids_cabeca:
                params_cabeca.append(param)
            else:
                params_backbone.append(param)
        return params_cabeca, params_backbone

    def train(self, mode: bool = True) -> ModeloTransferLearning:
        """Mantém camadas BatchNorm congeladas em eval() para preservar estatísticas do ImageNet."""
        super().train(mode)
        if mode and self.congelar_bn_congelada:
            for modulo in self.rede.modules():
                if isinstance(modulo, nn.modules.batchnorm._BatchNorm):
                    params = list(modulo.parameters(recurse=False))
                    if params and not any(p.requires_grad for p in params):
                        modulo.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Retorna logits de classificação."""
        return self.rede(x)


def descrever_estrategia_transfer(modelo: ModeloTransferLearning) -> str:
    """Retorna resumo legível das camadas congeladas e treináveis."""
    contagem = contar_parametros(modelo)
    pct_treinavel = 100.0 * contagem["treinaveis"] / max(contagem["total"], 1)
    congeladas = ", ".join(modelo.config["camadas_congeladas"]) or "nenhuma"
    treinaveis = ", ".join(modelo.config["camadas_treinaveis"]) or "nenhuma"
    return (
        f"Estratégia: {modelo.estrategia} (pré-treinado={modelo.pre_treinado}) | "
        f"Treináveis: {pct_treinavel:.2f}% | "
        f"Congeladas: [{congeladas}] | "
        f"Treinadas: [{treinaveis}]"
    )
