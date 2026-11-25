"""Ponto de entrada unificado para treinar, baixar/carregar e avaliar propostas de CNN."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import torch.nn as nn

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
        description=(
            "Executa um experimento de CNN no CIFAR-10: carrega/baixa checkpoint "
            "existente ou treina do zero, salva em experimentos/<exp-name>/ e avalia."
        ),
    )

    # Identificação do experimento e controle de checkpoints
    parser.add_argument(
        "--exp-name",
        default="01_baseline",
        help="Nome da pasta do experimento dentro de --output-dir (ex.: nome do shell).",
    )
    parser.add_argument(
        "--output-dir",
        default="experimentos",
        help="Diretório base onde os resultados e pesos de cada shell são salvos.",
    )
    parser.add_argument(
        "--model-url",
        default=None,
        help="URL opcional para baixar best_model.pt caso ainda não exista localmente.",
    )
    parser.add_argument(
        "--forcar-treino",
        action="store_true",
        help="Ignora checkpoint local/URL e força um novo treinamento.",
    )
    parser.add_argument(
        "--avaliar-teste",
        action="store_true",
        help="Avalia também no conjunto oficial de teste (10.000 imagens).",
    )
    parser.add_argument(
        "--dispositivo",
        default="auto",
        help="Dispositivo de execução ('auto', 'cpu', 'cuda', 'cuda:0').",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Limita a quantidade de batches por época/avaliação (útil para testes rápidos).",
    )

    # Dataset
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Diretório local onde o CIFAR-10 será baixado/armazenado (ignorado no Git).",
    )
    parser.add_argument(
        "--split-path",
        default="splits/cifar10_split.json",
        help="Caminho do JSON com a divisão estratificada fixa (45k treino / 5k val).",
    )
    parser.add_argument(
        "--data-augmentation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ativa ou desativa data augmentation no treinamento.",
    )
    parser.add_argument(
        "--apenas-baixar",
        action="store_true",
        help="Apenas baixa o CIFAR-10 para --data-dir e encerra.",
    )

    # Arquitetura da CNN
    parser.add_argument(
        "--modelo",
        choices=["baseline", "proposta"],
        default="proposta",
        help="Família da arquitetura ('baseline' -> CNNBaseline, 'proposta' -> CNNProposta).",
    )
    parser.add_argument(
        "--canais",
        nargs="+",
        type=int,
        default=None,
        help="Número de filtros por estágio (ex.: 32 64 128 ou 64 128 256).",
    )
    parser.add_argument(
        "--convs-por-bloco",
        type=int,
        default=2,
        help="Quantidade de convoluções por estágio na CNNProposta.",
    )
    parser.add_argument(
        "--kernel-size",
        type=int,
        default=3,
        help="Tamanho do kernel convolucional (ímpar: 3, 5, 7).",
    )
    parser.add_argument(
        "--ativacao",
        default="relu",
        help="Função de ativação ('relu', 'leaky_relu', 'elu', 'gelu', 'silu').",
    )
    parser.add_argument(
        "--tipo-pooling",
        default="max",
        help="Tipo de pooling entre estágios ('max' ou 'avg').",
    )
    parser.add_argument(
        "--batch-norm",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Ativa ou desativa BatchNorm2d (padrão: False na baseline, True na proposta).",
    )
    parser.add_argument(
        "--residual",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ativa ou desativa conexões residuais na CNNProposta.",
    )
    parser.add_argument(
        "--gap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ativa ou desativa Global Average Pooling na CNNProposta.",
    )
    parser.add_argument(
        "--dropout-conv",
        type=float,
        default=0.1,
        help="Taxa de Dropout2d nos blocos convolucionais da CNNProposta.",
    )
    parser.add_argument(
        "--dropout-fc",
        type=float,
        default=None,
        help="Dropout na cabeça densa (padrão: 0.0 na baseline, 0.3 na proposta).",
    )
    parser.add_argument(
        "--fc-hidden",
        type=int,
        default=256,
        help="Neurônios da camada densa oculta na CNNBaseline (0 remove a oculta).",
    )
    parser.add_argument(
        "--fc-dims",
        nargs="*",
        type=int,
        default=None,
        help="Dimensões das camadas densas ocultas na CNNProposta (vazio remove ocultas).",
    )

    # Hiperparâmetros de treinamento
    parser.add_argument("--epocas", type=int, default=30, help="Número de épocas de treino.")
    parser.add_argument("--batch-size", type=int, default=64, help="Tamanho do batch.")
    parser.add_argument(
        "--otimizador",
        default="adam",
        help="Otimizador ('adam', 'adamw', 'sgd', 'rmsprop').",
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Taxa de aprendizado inicial.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay (L2).")
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum (SGD/RMSprop).")
    parser.add_argument(
        "--scheduler",
        default="cosine",
        help="Scheduler de LR ('none', 'step', 'plateau', 'cosine').",
    )
    parser.add_argument(
        "--funcao-perda",
        default="cross_entropy",
        help="Função de perda ('cross_entropy' ou 'cross_entropy_label_smoothing').",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="Fator de suavização de rótulos em CrossEntropyLoss.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed para reprodutibilidade.")

    return parser.parse_args(argv)


def _construir_modelo(args: argparse.Namespace) -> nn.Module:
    """Instancia ``CNNBaseline`` ou ``CNNProposta`` a partir dos argumentos da CLI."""
    if args.modelo == "baseline":
        canais = tuple(args.canais) if args.canais is not None else (32, 64, 128)
        usar_bn = False if args.batch_norm is None else args.batch_norm
        dropout_fc = 0.0 if args.dropout_fc is None else args.dropout_fc
        fc_hidden = None if args.fc_hidden == 0 else args.fc_hidden
        return CNNBaseline(
            canais=canais,
            kernel_size=args.kernel_size,
            ativacao=args.ativacao,
            tipo_pooling=args.tipo_pooling,
            usar_batch_norm=usar_bn,
            dropout=dropout_fc,
            fc_hidden=fc_hidden,
        )

    canais = tuple(args.canais) if args.canais is not None else (64, 128, 256)
    usar_bn = True if args.batch_norm is None else args.batch_norm
    dropout_fc = 0.3 if args.dropout_fc is None else args.dropout_fc
    fc_dims = (128,) if args.fc_dims is None else tuple(args.fc_dims)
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


def _construir_config_treino(args: argparse.Namespace) -> ConfigTreinamento:
    """Constrói ``ConfigTreinamento`` a partir dos argumentos da CLI."""
    scheduler = None if args.scheduler.strip().lower() in {"", "none"} else args.scheduler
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


def main(argv: Sequence[str] | None = None) -> None:
    """Executa o fluxo completo: baixar/carregar modelo, treinar se necessário e avaliar."""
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

    # 1) Download automático do CIFAR-10 (se ausente) + split estratificado fixo 45k/5k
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

    # 2) Carrega checkpoint existente, baixa por URL ou inicia treinamento do zero
    tempo_treinamento_s: float | None = None
    best_epoch: int | None = None

    if checkpoint_path.exists() and not args.forcar_treino:
        print(f"Checkpoint local encontrado em '{checkpoint_path}'. Pulando treinamento.")
        ckpt = carregar_checkpoint(checkpoint_path, modelo, dispositivo)
        tempo_treinamento_s = ckpt.get("tempo_treinamento_s")
        best_epoch = ckpt.get("best_epoch")
    elif args.model_url and not args.forcar_treino:
        print(f"Baixando checkpoint de '{args.model_url}' para '{checkpoint_path}'...")
        baixar_checkpoint(args.model_url, checkpoint_path)
        ckpt = carregar_checkpoint(checkpoint_path, modelo, dispositivo)
        tempo_treinamento_s = ckpt.get("tempo_treinamento_s")
        best_epoch = ckpt.get("best_epoch")
        print("Checkpoint baixado e carregado. Pulando treinamento.")
    else:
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
        tempo_treinamento_s = res_treino["tempo_treinamento_s"]
        best_epoch = res_treino["best_epoch"]

        salvar_json(exp_dir / "historico.json", res_treino["historico"])
        plotar_curvas_treinamento(res_treino["historico"], exp_dir, args.exp_name)
        print(
            f"Treinamento concluído em {tempo_treinamento_s:.1f}s | "
            f"Melhor época: {best_epoch} (val_acc={res_treino['best_val_acc']:.4f}) | "
            f"Salvo em '{checkpoint_path}'."
        )

    # 3) Avaliação na validação (métricas + matriz de confusão)
    criterio = criar_funcao_perda(cfg_treino)
    res_val = avaliar_modelo(
        modelo,
        val_loader,
        criterio,
        dispositivo,
        max_batches=args.max_batches,
    )
    metricas_val = {
        "experimento": args.exp_name,
        "modelo": args.modelo,
        "model_config": getattr(modelo, "config", {}),
        "parametros": parametros,
        "best_epoch": best_epoch,
        "tempo_treinamento_s": tempo_treinamento_s,
        **res_val,
    }
    salvar_json(exp_dir / "metricas_val.json", metricas_val)
    plotar_matriz_confusao(res_val["matriz_confusao"], exp_dir, "val", args.exp_name)
    print(
        f"[Validação] Perda: {res_val['perda']:.4f} | "
        f"Acurácia: {res_val['acuracia']:.4f} | "
        f"Inferência: {res_val['ms_por_imagem']:.3f} ms/img"
    )

    # 4) Avaliação opcional no conjunto oficial de teste (10.000 imagens)
    if args.avaliar_teste:
        test_loader = carregar_dataloader_teste(
            data_dir=args.data_dir,
            batch_size=cfg_treino.tamanho_batch,
            download=True,
        )
        res_test = avaliar_modelo(
            modelo,
            test_loader,
            criterio,
            dispositivo,
            max_batches=args.max_batches,
        )
        metricas_test = {
            "experimento": args.exp_name,
            "modelo": args.modelo,
            "model_config": getattr(modelo, "config", {}),
            "parametros": parametros,
            "best_epoch": best_epoch,
            "tempo_treinamento_s": tempo_treinamento_s,
            **res_test,
        }
        salvar_json(exp_dir / "metricas_test.json", metricas_test)
        plotar_matriz_confusao(res_test["matriz_confusao"], exp_dir, "test", args.exp_name)
        print(
            f"[Teste]     Perda: {res_test['perda']:.4f} | "
            f"Acurácia: {res_test['acuracia']:.4f} | "
            f"Inferência: {res_test['ms_por_imagem']:.3f} ms/img"
        )


if __name__ == "__main__":
    main()
