"""Ponto de entrada CLI para treino e avaliação de CNNs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import (
    baixar_cifar10,
    carregar_dataloader_teste,
    carregar_dataloaders_treino_val,
)
from models import CNNBaseline, CNNProposta
from trainer import (
    avaliar_modelo,
    baixar_checkpoint,
    carregar_checkpoint,
    plotar_curvas_treinamento,
    plotar_matriz_confusao,
    salvar_json,
    treinar_modelo,
)
from utils import (
    ConfigTreinamento,
    contar_parametros,
    criar_funcao_perda,
    definir_seed,
    descrever_modelo,
    selecionar_dispositivo,
)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treina, carrega/baixa checkpoint e avalia uma CNN no CIFAR-10.",
    )

    # Experimento
    parser.add_argument("--exp-name", default="01_baseline", help="Nome da pasta do experimento.")
    parser.add_argument("--output-dir", default="experimentos", help="Diretório base de saída.")
    parser.add_argument("--model-url", default=None, help="URL opcional para baixar best_model.pt.")
    parser.add_argument("--forcar-treino", action="store_true", help="Força novo treinamento.")
    parser.add_argument(
        "--avaliar-teste",
        action="store_true",
        help="Avalia no conjunto de teste (10.000 imagens).",
    )
    parser.add_argument("--dispositivo", default="auto", help="Dispositivo ('auto', 'cpu', 'cuda').")
    parser.add_argument("--max-batches", type=int, default=None, help="Limite de batches por etapa.")

    # Dataset
    parser.add_argument("--data-dir", default="data", help="Diretório local do CIFAR-10.")
    parser.add_argument(
        "--split-path",
        default="splits/cifar10_split.json",
        help="JSON do split estratificado 45k/5k.",
    )
    parser.add_argument(
        "--data-augmentation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ativa ou desativa data augmentation no treino.",
    )
    parser.add_argument("--apenas-baixar", action="store_true", help="Apenas baixa o CIFAR-10.")

    # Modelo
    parser.add_argument(
        "--modelo",
        choices=["baseline", "proposta"],
        default="proposta",
        help="Arquitetura ('baseline' ou 'proposta').",
    )
    parser.add_argument("--canais", nargs="+", type=int, default=None, help="Filtros por estágio.")
    parser.add_argument("--convs-por-bloco", type=int, default=2, help="Convs por bloco na proposta.")
    parser.add_argument("--kernel-size", type=int, default=3, help="Tamanho do kernel (ímpar).")
    parser.add_argument("--ativacao", default="relu", help="Função de ativação.")
    parser.add_argument("--tipo-pooling", default="max", help="Tipo de pooling ('max' ou 'avg').")
    parser.add_argument(
        "--batch-norm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Ativa ou desativa BatchNorm2d.",
    )
    parser.add_argument(
        "--residual",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ativa ou desativa conexões residuais.",
    )
    parser.add_argument(
        "--gap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ativa ou desativa Global Average Pooling.",
    )
    parser.add_argument("--dropout-conv", type=float, default=0.1, help="Dropout2d nos blocos.")
    parser.add_argument("--dropout-fc", type=float, default=None, help="Dropout na cabeça densa.")
    parser.add_argument("--fc-hidden", type=int, default=256, help="Neurônios da FC na baseline.")
    parser.add_argument("--fc-dims", nargs="*", type=int, default=None, help="Camadas FC na proposta.")

    # Treinamento
    parser.add_argument("--epocas", type=int, default=30, help="Número de épocas.")
    parser.add_argument("--batch-size", type=int, default=64, help="Tamanho do batch.")
    parser.add_argument("--otimizador", default="adam", help="Otimizador.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Taxa de aprendizado inicial.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay (L2).")
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum (SGD/RMSprop).")
    parser.add_argument("--scheduler", default="cosine", help="Scheduler de LR.")
    parser.add_argument("--funcao-perda", default="cross_entropy", help="Função de perda.")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing.")
    parser.add_argument("--seed", type=int, default=42, help="Seed de reprodutibilidade.")

    return parser.parse_args(argv)


def _construir_baseline(args: argparse.Namespace) -> CNNBaseline:
    """Instancia CNNBaseline a partir dos argumentos CLI."""
    if args.canais is not None:
        canais = tuple(args.canais)
    else:
        canais = (32, 64, 128)

    if args.batch_norm is None:
        usar_bn = False
    else:
        usar_bn = args.batch_norm

    if args.dropout_fc is None:
        dropout_fc = 0.0
    else:
        dropout_fc = args.dropout_fc

    if args.fc_hidden == 0:
        fc_hidden = None
    else:
        fc_hidden = args.fc_hidden

    return CNNBaseline(
        canais=canais,
        kernel_size=args.kernel_size,
        ativacao=args.ativacao,
        tipo_pooling=args.tipo_pooling,
        usar_batch_norm=usar_bn,
        dropout=dropout_fc,
        fc_hidden=fc_hidden,
    )


def _construir_proposta(args: argparse.Namespace) -> CNNProposta:
    """Instancia CNNProposta a partir dos argumentos CLI."""
    if args.canais is not None:
        canais = tuple(args.canais)
    else:
        canais = (64, 128, 256)

    if args.batch_norm is None:
        usar_bn = True
    else:
        usar_bn = args.batch_norm

    if args.dropout_fc is None:
        dropout_fc = 0.3
    else:
        dropout_fc = args.dropout_fc

    if args.fc_dims is None:
        fc_dims = (128,)
    else:
        fc_dims = tuple(args.fc_dims)

    return CNNProposta(
        canais=canais,
        convs_por_bloco=args.convs_por_bloco,
        kernel_size=args.kernel_size,
        ativacao=args.ativacao,
        tipo_pooling=args.tipo_pooling,
        usar_batch_norm=usar_bn,
        usar_residual=args.residual,
        dropout_conv=args.dropout_conv,
        usar_global_avg_pool=args.gap,
        fc_dims=fc_dims,
        dropout_fc=dropout_fc,
    )


def _construir_modelo(args: argparse.Namespace) -> nn.Module:
    """Seleciona e instancia a arquitetura solicitada."""
    if args.modelo == "baseline":
        return _construir_baseline(args)
    return _construir_proposta(args)


def _construir_config_treino(args: argparse.Namespace) -> ConfigTreinamento:
    """Constrói ConfigTreinamento a partir dos argumentos CLI."""
    scheduler_limpo = args.scheduler.strip().lower()
    if scheduler_limpo in {"", "none"}:
        scheduler = None
    else:
        scheduler = args.scheduler

    return ConfigTreinamento(
        funcao_perda=args.funcao_perda,
        label_smoothing=args.label_smoothing,
        otimizador=args.otimizador,
        taxa_aprendizado=args.lr,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        tamanho_batch=args.batch_size,
        num_epocas=args.epocas,
        scheduler=scheduler,
        seed=args.seed,
    )


def _carregar_ou_treinar_modelo(
    args: argparse.Namespace,
    modelo: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg_treino: ConfigTreinamento,
    dispositivo: torch.device,
    exp_dir: Path,
    checkpoint_path: Path,
) -> tuple[float | None, int | None]:
    """Carrega checkpoint local/URL ou treina o modelo do zero."""
    if checkpoint_path.exists() and not args.forcar_treino:
        print(f"Checkpoint local encontrado em '{checkpoint_path}'. Pulando treinamento.")
        ckpt = carregar_checkpoint(checkpoint_path, modelo, dispositivo)
        return ckpt.get("tempo_treinamento_s"), ckpt.get("best_epoch")

    if args.model_url and not args.forcar_treino:
        print(f"Baixando checkpoint de '{args.model_url}' para '{checkpoint_path}'...")
        baixar_checkpoint(args.model_url, checkpoint_path)
        ckpt = carregar_checkpoint(checkpoint_path, modelo, dispositivo)
        print("Checkpoint baixado e carregado. Pulando treinamento.")
        return ckpt.get("tempo_treinamento_s"), ckpt.get("best_epoch")

    print(
        f"Nenhum modelo salvo encontrado (ou --forcar-treino ativo). "
        f"Iniciando treinamento por {cfg_treino.num_epocas} épocas..."
    )
    res_treino = treinar_modelo(
        modelo=modelo,
        train_loader=train_loader,
        val_loader=val_loader,
        config=cfg_treino,
        dispositivo=dispositivo,
        checkpoint_path=checkpoint_path,
        tipo_modelo=args.modelo,
        max_batches=args.max_batches,
    )
    salvar_json(exp_dir / "historico.json", res_treino["historico"])
    plotar_curvas_treinamento(res_treino["historico"], exp_dir, args.exp_name)

    tempo_treinamento_s = res_treino["tempo_treinamento_s"]
    best_epoch = res_treino["best_epoch"]
    print(
        f"Treinamento concluído em {tempo_treinamento_s:.1f}s | "
        f"Melhor época: {best_epoch} (val_acc={res_treino['best_val_acc']:.4f}) | "
        f"Salvo em '{checkpoint_path}'."
    )
    return tempo_treinamento_s, best_epoch


def _avaliar_e_salvar(
    args: argparse.Namespace,
    modelo: nn.Module,
    dataloader: DataLoader,
    criterio: nn.Module,
    dispositivo: torch.device,
    exp_dir: Path,
    split_nome: str,
    rotulo_log: str,
    parametros: dict[str, int],
    best_epoch: int | None,
    tempo_treinamento_s: float | None,
) -> None:
    """Avalia o modelo em um split, salva JSON e plota matriz de confusão."""
    res = avaliar_modelo(
        modelo=modelo,
        dataloader=dataloader,
        criterio=criterio,
        dispositivo=dispositivo,
        max_batches=args.max_batches,
    )
    metricas = {
        "experimento": args.exp_name,
        "modelo": args.modelo,
        "model_config": getattr(modelo, "config", {}),
        "parametros": parametros,
        "best_epoch": best_epoch,
        "tempo_treinamento_s": tempo_treinamento_s,
        **res,
    }
    salvar_json(exp_dir / f"metricas_{split_nome}.json", metricas)
    plotar_matriz_confusao(res["matriz_confusao"], exp_dir, split_nome, args.exp_name)
    print(
        f"[{rotulo_log}] Perda: {res['perda']:.4f} | "
        f"Acurácia: {res['acuracia']:.4f} | "
        f"Inferência: {res['ms_por_imagem']:.3f} ms/img"
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Executa o fluxo completo do experimento."""
    args = _parse_args(argv)
    if args.batch_size < 1:
        raise ValueError(f"--batch-size deve ser >= 1; recebido {args.batch_size}.")
    if args.max_batches is not None and args.max_batches < 1:
        raise ValueError(f"--max-batches deve ser >= 1; recebido {args.max_batches}.")

    if args.apenas_baixar:
        caminho = baixar_cifar10(args.data_dir)
        print(f"CIFAR-10 pronto em '{caminho}'.")
        return

    cfg_treino = _construir_config_treino(args)
    definir_seed(cfg_treino.seed)
    dispositivo = selecionar_dispositivo(args.dispositivo)

    modelo = _construir_modelo(args).to(dispositivo)
    parametros = contar_parametros(modelo)

    exp_dir = Path(args.output_dir) / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = exp_dir / "best_model.pt"

    print(f"=== Experimento: {args.exp_name} ===")
    print(f"Dispositivo: {dispositivo}")
    print(descrever_modelo(modelo, args.exp_name))

    # Dados e split fixo
    train_loader, val_loader = carregar_dataloaders_treino_val(
        data_dir=args.data_dir,
        batch_size=cfg_treino.tamanho_batch,
        seed=cfg_treino.seed,
        split_path=args.split_path,
        usar_data_augmentation=args.data_augmentation,
        download=True,
    )
    print(
        f"CIFAR-10 carregado | Treino: {len(train_loader.dataset):,} imagens | "
        f"Validação: {len(val_loader.dataset):,} imagens"
    )

    tempo_treinamento_s, best_epoch = _carregar_ou_treinar_modelo(
        args=args,
        modelo=modelo,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg_treino=cfg_treino,
        dispositivo=dispositivo,
        exp_dir=exp_dir,
        checkpoint_path=checkpoint_path,
    )

    # Avaliação na validação
    criterio = criar_funcao_perda(cfg_treino)
    _avaliar_e_salvar(
        args=args,
        modelo=modelo,
        dataloader=val_loader,
        criterio=criterio,
        dispositivo=dispositivo,
        exp_dir=exp_dir,
        split_nome="val",
        rotulo_log="Validação",
        parametros=parametros,
        best_epoch=best_epoch,
        tempo_treinamento_s=tempo_treinamento_s,
    )

    # Avaliação opcional no teste
    if args.avaliar_teste:
        test_loader = carregar_dataloader_teste(
            data_dir=args.data_dir,
            batch_size=cfg_treino.tamanho_batch,
            download=True,
        )
        _avaliar_e_salvar(
            args=args,
            modelo=modelo,
            dataloader=test_loader,
            criterio=criterio,
            dispositivo=dispositivo,
            exp_dir=exp_dir,
            split_nome="test",
            rotulo_log="Teste",
            parametros=parametros,
            best_epoch=best_epoch,
            tempo_treinamento_s=tempo_treinamento_s,
        )


if __name__ == "__main__":
    main()
