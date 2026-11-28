"""Treinamento, checkpoints, avaliação e gráficos."""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from dataset import CLASSES_CIFAR10
from utils import (
    ConfigTreinamento,
    contar_parametros,
    criar_componentes_treinamento,
)


def _normalizar_para_json(valor: Any) -> Any:
    """Converte estruturas aninhadas em formatos compatíveis com JSON."""
    if isinstance(valor, dict):
        return {str(k): _normalizar_para_json(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [_normalizar_para_json(v) for v in valor]
    return valor


def baixar_checkpoint(url: str, destino: Path) -> Path:
    """Baixa um checkpoint de forma atômica."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destino.with_suffix(destino.suffix + ".tmp")
    try:
        urllib.request.urlretrieve(url, str(temp_path))
        temp_path.replace(destino)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
    return destino


def salvar_checkpoint(
    caminho: Path,
    modelo: nn.Module,
    tipo_modelo: str,
    config_treino: ConfigTreinamento,
    metadados: dict[str, Any],
) -> Path:
    """Salva pesos e metadados compatíveis com weights_only=True."""
    caminho.parent.mkdir(parents=True, exist_ok=True)

    state_dict_cpu: dict[str, torch.Tensor] = {}
    for nome, tensor in modelo.state_dict().items():
        state_dict_cpu[nome] = tensor.detach().cpu()

    pacote = {
        "model_state_dict": state_dict_cpu,
        "model_type": str(tipo_modelo),
        "model_config": _normalizar_para_json(getattr(modelo, "config", {})),
        "train_config": asdict(config_treino),
        "parametros": contar_parametros(modelo),
        "best_epoch": int(metadados["best_epoch"]),
        "best_val_acc": float(metadados["best_val_acc"]),
        "best_val_loss": float(metadados["best_val_loss"]),
        "tempo_treinamento_s": float(metadados["tempo_treinamento_s"]),
        "historico": _normalizar_para_json(metadados["historico"]),
    }
    torch.save(pacote, caminho)
    return caminho


def carregar_checkpoint(
    caminho: Path,
    modelo: nn.Module,
    dispositivo: torch.device,
) -> dict[str, Any]:
    """Carrega checkpoint salvo para o modelo."""
    checkpoint = torch.load(caminho, map_location=dispositivo, weights_only=True)
    modelo.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


def avaliar_modelo(
    modelo: nn.Module,
    dataloader: DataLoader,
    criterio: nn.Module,
    dispositivo: torch.device,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Avalia o modelo e retorna métricas e matriz de confusão."""
    modelo.eval()
    perda_total = 0.0
    acertos = 0
    total_amostras = 0
    y_true: list[int] = []
    y_pred: list[int] = []

    if dispositivo.type == "cuda":
        torch.cuda.synchronize()
    inicio = time.perf_counter()

    with torch.no_grad():
        for idx, (imagens, rotulos) in enumerate(dataloader):
            if max_batches is not None and idx >= max_batches:
                break

            imagens = imagens.to(dispositivo, non_blocking=True)
            rotulos = rotulos.to(dispositivo, non_blocking=True)

            logits = modelo(imagens)
            perda = criterio(logits, rotulos)

            batch_size = rotulos.size(0)
            preds = logits.argmax(dim=1)
            acertos_batch = int((preds == rotulos).sum().item())

            perda_total += float(perda.item()) * batch_size
            acertos += acertos_batch
            total_amostras += batch_size

            y_true.extend(rotulos.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    if dispositivo.type == "cuda":
        torch.cuda.synchronize()
    tempo_inferencia_s = time.perf_counter() - inicio

    if total_amostras == 0:
        raise ValueError("Nenhuma amostra processada na avaliação.")

    labels_indices = list(range(len(CLASSES_CIFAR10)))
    matriz = confusion_matrix(y_true, y_pred, labels=labels_indices).tolist()
    relatorio = classification_report(
        y_true,
        y_pred,
        labels=labels_indices,
        target_names=list(CLASSES_CIFAR10),
        output_dict=True,
        zero_division=0,
    )

    return {
        "perda": perda_total / total_amostras,
        "acuracia": acertos / total_amostras,
        "total_amostras": total_amostras,
        "tempo_inferencia_s": tempo_inferencia_s,
        "ms_por_imagem": (tempo_inferencia_s * 1000.0) / total_amostras,
        "matriz_confusao": matriz,
        "relatorio_por_classe": relatorio,
    }


def _treinar_uma_epoca(
    modelo: nn.Module,
    train_loader: DataLoader,
    criterio: nn.Module,
    otimizador: Optimizer,
    dispositivo: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Executa uma época de treino retornando perda e acurácia médias."""
    modelo.train()
    train_loss_soma = 0.0
    train_acertos = 0
    train_total = 0
    usar_amp = scaler is not None and dispositivo.type == "cuda"

    for idx, (imagens, rotulos) in enumerate(train_loader):
        if max_batches is not None and idx >= max_batches:
            break

        imagens = imagens.to(dispositivo, non_blocking=True)
        rotulos = rotulos.to(dispositivo, non_blocking=True)

        otimizador.zero_grad(set_to_none=True)
        if usar_amp:
            with torch.amp.autocast("cuda"):
                logits = modelo(imagens)
                perda = criterio(logits, rotulos)
            scaler.scale(perda).backward()
            scaler.step(otimizador)
            scaler.update()
        else:
            logits = modelo(imagens)
            perda = criterio(logits, rotulos)
            perda.backward()
            otimizador.step()

        batch_size = rotulos.size(0)
        preds = logits.argmax(dim=1)
        acertos_batch = int((preds == rotulos).sum().item())

        train_loss_soma += float(perda.item()) * batch_size
        train_acertos += acertos_batch
        train_total += batch_size

    if train_total == 0:
        raise ValueError("Nenhuma amostra processada no treinamento.")

    return train_loss_soma / train_total, train_acertos / train_total


def _melhorou_validacao(
    val_acc: float,
    val_loss: float,
    best_val_acc: float,
    best_val_loss: float,
) -> bool:
    """Verifica se a validação superou o melhor marco anterior."""
    if val_acc > best_val_acc:
        return True
    if val_acc == best_val_acc and val_loss < best_val_loss:
        return True
    return False


def treinar_modelo(
    modelo: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: ConfigTreinamento,
    dispositivo: torch.device,
    checkpoint_path: Path,
    tipo_modelo: str,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Treina o modelo e salva os melhores pesos na validação."""
    if config.num_epocas < 1:
        raise ValueError(f"num_epocas deve ser >= 1; recebido {config.num_epocas}.")

    criterio, otimizador, scheduler = criar_componentes_treinamento(modelo, config)
    scaler = torch.amp.GradScaler("cuda") if (config.usar_amp and dispositivo.type == "cuda") else None
    historico: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    best_epoch = 0
    best_val_acc = -1.0
    best_val_loss = float("inf")
    inicio_treino = time.perf_counter()

    for epoca in range(1, config.num_epocas + 1):
        inicio_epoca = time.perf_counter()
        lr_atual = float(otimizador.param_groups[0]["lr"])

        train_loss, train_acc = _treinar_uma_epoca(
            modelo=modelo,
            train_loader=train_loader,
            criterio=criterio,
            otimizador=otimizador,
            dispositivo=dispositivo,
            scaler=scaler,
            max_batches=max_batches,
        )

        res_val = avaliar_modelo(
            modelo=modelo,
            dataloader=val_loader,
            criterio=criterio,
            dispositivo=dispositivo,
            max_batches=max_batches,
        )
        val_loss = float(res_val["perda"])
        val_acc = float(res_val["acuracia"])

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_loss)
        elif scheduler is not None:
            scheduler.step()

        historico["train_loss"].append(train_loss)
        historico["train_acc"].append(train_acc)
        historico["val_loss"].append(val_loss)
        historico["val_acc"].append(val_acc)
        historico["lr"].append(lr_atual)

        tempo_total_ate_agora = time.perf_counter() - inicio_treino
        tempo_epoca = time.perf_counter() - inicio_epoca

        melhorou = _melhorou_validacao(val_acc, val_loss, best_val_acc, best_val_loss)
        if melhorou:
            best_epoch = epoca
            best_val_acc = val_acc
            best_val_loss = val_loss
            salvar_checkpoint(
                caminho=checkpoint_path,
                modelo=modelo,
                tipo_modelo=tipo_modelo,
                config_treino=config,
                metadados={
                    "best_epoch": best_epoch,
                    "best_val_acc": best_val_acc,
                    "best_val_loss": best_val_loss,
                    "tempo_treinamento_s": tempo_total_ate_agora,
                    "historico": historico,
                },
            )
            marca_melhor = " *"
        else:
            marca_melhor = ""

        print(
            f"Época {epoca:02d}/{config.num_epocas:02d} ({tempo_epoca:.1f}s) | "
            f"LR: {lr_atual:.2e} | "
            f"Treino: loss={train_loss:.4f}, acc={train_acc:.4f} | "
            f"Val: loss={val_loss:.4f}, acc={val_acc:.4f}{marca_melhor}"
        )

    tempo_treinamento_s = time.perf_counter() - inicio_treino

    # Recarrega melhor modelo e registra tempo total final
    carregar_checkpoint(checkpoint_path, modelo, dispositivo)
    salvar_checkpoint(
        caminho=checkpoint_path,
        modelo=modelo,
        tipo_modelo=tipo_modelo,
        config_treino=config,
        metadados={
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "best_val_loss": best_val_loss,
            "tempo_treinamento_s": tempo_treinamento_s,
            "historico": historico,
        },
    )

    return {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "tempo_treinamento_s": tempo_treinamento_s,
        "historico": historico,
    }


def salvar_json(caminho: Path, dados: dict[str, Any]) -> Path:
    """Salva dicionário formatado em JSON UTF-8."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(
        json.dumps(dados, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return caminho


def plotar_curvas_treinamento(
    historico: dict[str, list[float]],
    exp_dir: Path,
    titulo: str,
) -> None:
    """Plota curvas de perda e acurácia em PDF e PNG."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    epocas = list(range(1, len(historico["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epocas, historico["train_loss"], label="Treino", marker="o", markersize=3)
    axes[0].plot(epocas, historico["val_loss"], label="Validação", marker="s", markersize=3)
    axes[0].set_title("Função de Perda por Época")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Perda (Loss)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epocas, historico["train_acc"], label="Treino", marker="o", markersize=3)
    axes[1].plot(epocas, historico["val_acc"], label="Validação", marker="s", markersize=3)
    axes[1].set_title("Acurácia por Época")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Acurácia")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(exp_dir / "curvas_treinamento.pdf")
    fig.savefig(exp_dir / "curvas_treinamento.png", dpi=150)
    plt.close(fig)


def plotar_matriz_confusao(
    matriz: list[list[int]],
    exp_dir: Path,
    split_nome: str,
    titulo: str,
) -> None:
    """Plota matriz de confusão 10x10 em PDF e PNG."""
    exp_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        matriz,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=list(CLASSES_CIFAR10),
        yticklabels=list(CLASSES_CIFAR10),
        ax=ax,
    )
    ax.set_xlabel("Classe Predita")
    ax.set_ylabel("Classe Verdadeira")
    ax.set_title(f"{titulo} — Matriz de Confusão ({split_nome})")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    fig.savefig(exp_dir / f"matriz_confusao_{split_nome}.pdf")
    fig.savefig(exp_dir / f"matriz_confusao_{split_nome}.png", dpi=150)
    plt.close(fig)
