"""Ponto de entrada: baixa/carrega o CIFAR-10 e testa os modelos configurados."""

from __future__ import annotations

import argparse
from typing import Sequence

from dataset import (
    baixar_cifar10,
    carregar_dataloaders_treino_val,
)
from models import CNNBaseline, CNNProposta
from utils import ConfigTreinamento, criar_componentes_treinamento, descrever_modelo


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepara o CIFAR-10 (download automático + split) e valida os modelos.",
    )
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
        "--batch-size",
        type=int,
        default=None,
        help="Sobrescreve o tamanho do batch definido em ConfigTreinamento.",
    )
    parser.add_argument(
        "--sem-augmentation",
        action="store_true",
        help="Desativa data augmentation no conjunto de treinamento.",
    )
    parser.add_argument(
        "--apenas-baixar",
        action="store_true",
        help="Apenas baixa o CIFAR-10 para --data-dir e encerra.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Baixa (se necessário) e carrega o CIFAR-10, valida os modelos e configura o treino."""
    args = _parse_args(argv)
    cfg_padrao = ConfigTreinamento()
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError(f"--batch-size deve ser >= 1; recebido {args.batch_size}.")
        cfg_padrao.tamanho_batch = args.batch_size

    if args.apenas_baixar:
        caminho = baixar_cifar10(args.data_dir)
        print(f"CIFAR-10 pronto em '{caminho}'.")
        return

    # 1) Download automático (se ausente) + divisão estratificada fixa 45k/5k
    train_loader, val_loader = carregar_dataloaders_treino_val(
        data_dir=args.data_dir,
        batch_size=cfg_padrao.tamanho_batch,
        seed=cfg_padrao.seed,
        split_path=args.split_path,
        usar_data_augmentation=not args.sem_augmentation,
        download=True,
    )
    print(
        f"CIFAR-10 carregado | Treino: {len(train_loader.dataset):,} imagens | "
        f"Validação: {len(val_loader.dataset):,} imagens"
    )

    imagens, rotulos = next(iter(train_loader))

    # 2) Instanciação da baseline e da CNN proposta padrão com lote real do CIFAR-10
    modelo_baseline = CNNBaseline()
    modelo_proposto = CNNProposta()

    saida_base = modelo_baseline(imagens)
    saida_prop = modelo_proposto(imagens)

    print(descrever_modelo(modelo_baseline, "Baseline"))
    print(f"  Entrada: {tuple(imagens.shape)} | Rótulos: {tuple(rotulos.shape)} | Saída baseline: {tuple(saida_base.shape)}")
    print(descrever_modelo(modelo_proposto, "Proposta"))
    print(f"  Saída proposta: {tuple(saida_prop.shape)}")

    # 3) Criação dos componentes de treinamento com a configuração padrão
    perda, otimizador, scheduler = criar_componentes_treinamento(modelo_proposto, cfg_padrao)
    print(
        f"Treinamento padrão: loss={perda.__class__.__name__}, "
        f"opt={otimizador.__class__.__name__}, "
        f"sched={scheduler.__class__.__name__ if scheduler else None}"
    )

    # 4) Lembrete: o conjunto de teste (10.000 imagens) só deve ser carregado após escolher
    #    a melhor configuração pela validação:
    # from dataset import carregar_dataloader_teste
    # test_loader = carregar_dataloader_teste(data_dir=args.data_dir, batch_size=cfg_padrao.tamanho_batch)

    # 5) Exemplos comentados de variações controladas (1 alteração por experimento):
    # var_profundidade = CNNProposta(canais=(64, 128, 256, 512))
    # var_kernel_5 = CNNProposta(kernel_size=5)
    # var_sem_bn = CNNProposta(usar_batch_norm=False)
    # var_sem_residual = CNNProposta(usar_residual=False)
    # var_ativacao_gelu = CNNProposta(ativacao="gelu")
    # cfg_sgd = ConfigTreinamento(otimizador="sgd", taxa_aprendizado=1e-2, scheduler="step")


if __name__ == "__main__":
    main()
