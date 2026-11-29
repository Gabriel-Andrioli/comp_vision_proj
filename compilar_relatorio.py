"""Compila o relatório LaTeX e gera o PDF na pasta context/."""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Sequence

EXTENSOES_AUXILIARES = (
    ".aux",
    ".bbl",
    ".blg",
    ".log",
    ".out",
    ".toc",
    ".fls",
    ".fdb_latexmk",
    ".synctex.gz",
)

LIMITE_PAGINAS = 10


def _localizar_executavel_windows(nome: str, candidatos_dir: Sequence[Path]) -> str | None:
    """Procura um binário no PATH ou em diretórios padrão de instalação no Windows."""
    encontrado = shutil.which(nome)
    if encontrado:
        return encontrado

    sufixo = ".exe" if os.name == "nt" and not nome.endswith(".exe") else ""
    for pasta in candidatos_dir:
        caminho = pasta / f"{nome}{sufixo}"
        if caminho.is_file():
            return str(caminho)
    return None


def _diretorios_tex_windows() -> list[Path]:
    """Lista diretórios usuais de MiKTeX e TeX Live no Windows."""
    if os.name != "nt":
        return []

    candidatos: list[Path] = []
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidatos.append(Path(local_app) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64")
    candidatos.append(Path(r"C:\Program Files\MiKTeX\miktex\bin\x64"))

    texlive_root = Path(r"C:\texlive")
    if texlive_root.is_dir():
        for sub in sorted(texlive_root.iterdir(), reverse=True):
            win_bin = sub / "bin" / "windows"
            win32_bin = sub / "bin" / "win32"
            if win_bin.is_dir():
                candidatos.append(win_bin)
            if win32_bin.is_dir():
                candidatos.append(win32_bin)
    return candidatos


def _executar(cmd: Sequence[str], cwd: Path, label: str) -> None:
    """Executa um comando externo exibindo saída apenas se houver erro."""
    print(f"  -> {label}: {' '.join(cmd)}")
    resultado = subprocess.run(
        list(cmd),
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if resultado.returncode != 0:
        if resultado.stdout:
            print(resultado.stdout[-2500:], file=sys.stderr)
        if resultado.stderr:
            print(resultado.stderr[-2500:], file=sys.stderr)
        raise RuntimeError(f"Falha ao executar '{label}' (código {resultado.returncode}).")


def _compilar_pdflatex(tex_path: Path) -> None:
    """Executa a sequência pdflatex -> bibtex -> pdflatex -> pdflatex localmente."""
    dirs_win = _diretorios_tex_windows()
    pdflatex = _localizar_executavel_windows("pdflatex", dirs_win)
    bibtex = _localizar_executavel_windows("bibtex", dirs_win)
    if not pdflatex or not bibtex:
        raise FileNotFoundError("pdflatex e/ou bibtex não encontrados localmente.")

    workdir = tex_path.parent
    stem = tex_path.stem
    nome_tex = tex_path.name
    flags = ["-interaction=nonstopmode", "-halt-on-error", nome_tex]

    _executar([pdflatex, *flags], workdir, "pdflatex (1/3)")
    _executar([bibtex, stem], workdir, "bibtex")
    _executar([pdflatex, *flags], workdir, "pdflatex (2/3)")
    _executar([pdflatex, *flags], workdir, "pdflatex (3/3)")


def _compilar_tectonic(tex_path: Path) -> None:
    """Compila usando Tectonic (resolve referências e passagens automaticamente)."""
    tectonic = _localizar_executavel_windows("tectonic", _diretorios_tex_windows())
    if not tectonic:
        raise FileNotFoundError("tectonic não encontrado localmente.")

    _executar([tectonic, tex_path.name], tex_path.parent, "tectonic")


def _wsl_tem_latex() -> bool:
    """Verifica se há WSL com pdflatex e bibtex disponíveis."""
    if os.name != "nt" or not shutil.which("wsl"):
        return False
    probe = subprocess.run(
        ["wsl", "sh", "-lc", "command -v pdflatex >/dev/null 2>&1 && command -v bibtex >/dev/null 2>&1"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return probe.returncode == 0


def _compilar_wsl(tex_path: Path) -> None:
    """Compila via WSL executando pdflatex/bibtex no diretório do arquivo .tex."""
    if not _wsl_tem_latex():
        raise FileNotFoundError("WSL sem pdflatex/bibtex disponíveis.")

    workdir_win = str(tex_path.parent.resolve()).replace("\\", "/")
    res_path = subprocess.run(
        ["wsl", "wslpath", "-u", workdir_win],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res_path.returncode != 0:
        raise RuntimeError("Não foi possível converter caminho para o WSL via wslpath.")

    workdir_wsl = res_path.stdout.strip()
    nome_tex = shlex.quote(tex_path.name)
    stem = shlex.quote(tex_path.stem)
    script_wsl = (
        f"cd {shlex.quote(workdir_wsl)} && "
        f"pdflatex -interaction=nonstopmode -halt-on-error {nome_tex} && "
        f"bibtex {stem} && "
        f"pdflatex -interaction=nonstopmode -halt-on-error {nome_tex} && "
        f"pdflatex -interaction=nonstopmode -halt-on-error {nome_tex}"
    )
    _executar(["wsl", "sh", "-lc", script_wsl], tex_path.parent, "wsl (pdflatex + bibtex)")


def _docker_ativo() -> bool:
    """Verifica se o CLI e o daemon do Docker estão ativos."""
    if not shutil.which("docker"):
        return False
    probe = subprocess.run(
        ["docker", "info"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return probe.returncode == 0


def _compilar_docker(tex_path: Path, project_root: Path, imagem: str) -> None:
    """Compila montando a raiz do projeto em container Docker."""
    if not shutil.which("docker"):
        raise FileNotFoundError("Docker não encontrado no PATH.")
    if not _docker_ativo():
        raise RuntimeError("Docker está instalado, mas o daemon não está em execução.")

    rel_dir = tex_path.parent.resolve().relative_to(project_root.resolve()).as_posix()
    workdir_container = f"/work/{rel_dir}" if rel_dir != "." else "/work"
    nome_tex = shlex.quote(tex_path.name)
    stem = shlex.quote(tex_path.stem)
    cmd_container = (
        f"pdflatex -interaction=nonstopmode -halt-on-error {nome_tex} && "
        f"bibtex {stem} && "
        f"pdflatex -interaction=nonstopmode -halt-on-error {nome_tex} && "
        f"pdflatex -interaction=nonstopmode -halt-on-error {nome_tex}"
    )
    _executar(
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{project_root.resolve()}:/work",
            "-w",
            workdir_container,
            imagem,
            "sh",
            "-lc",
            cmd_container,
        ],
        project_root,
        f"docker ({imagem})",
    )


def _limpar_auxiliares(tex_path: Path) -> int:
    """Remove arquivos auxiliares de compilação no diretório do .tex."""
    removidos = 0
    for ext in EXTENSOES_AUXILIARES:
        alvo = tex_path.with_suffix(ext)
        if ext == ".synctex.gz":
            alvo = tex_path.parent / f"{tex_path.stem}.synctex.gz"
        if alvo.is_file():
            alvo.unlink()
            removidos += 1
    return removidos


def _contar_paginas_pdf(pdf_path: Path) -> int | None:
    """Conta páginas do PDF usando pypdf (se disponível) ou inspeção de objetos/streams."""
    try:
        from pypdf import PdfReader  # type: ignore

        return len(PdfReader(str(pdf_path)).pages)
    except Exception:
        pass

    try:
        conteudo = pdf_path.read_bytes()
        buffers = [conteudo]
        for bloco in re.findall(rb"stream\r?\n(.*?)\r?\nendstream", conteudo, flags=re.S):
            try:
                buffers.append(zlib.decompress(bloco))
            except Exception:
                continue

        combinado = b"\n".join(buffers)
        contagens = [
            int(n)
            for padrao in (
                rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)",
                rb"/Count\s+(\d+)[^>]*?/Type\s*/Pages\b",
            )
            for n in re.findall(padrao, combinado)
        ]
        if contagens:
            return max(contagens)
        paginas = re.findall(rb"/Type\s*/Page\b(?!s)", combinado)
        return len(paginas) if paginas else None
    except Exception:
        return None


def _detectar_motor_auto(tex_path: Path) -> str | None:
    """Seleciona o primeiro motor de compilação disponível no ambiente."""
    dirs_win = _diretorios_tex_windows()
    if _localizar_executavel_windows("pdflatex", dirs_win) and _localizar_executavel_windows("bibtex", dirs_win):
        return "pdflatex"
    if _localizar_executavel_windows("tectonic", dirs_win):
        return "tectonic"
    if _wsl_tem_latex():
        return "wsl"
    if _docker_ativo():
        return "docker"
    return None


def _imprimir_instrucoes_instalacao() -> None:
    """Exibe instruções objetivas quando nenhum compilador LaTeX está ativo."""
    print(
        "\nNenhum compilador LaTeX ativo foi encontrado neste ambiente.\n"
        "Opções rápidas para habilitar a compilação via `python compilar_relatorio.py`:\n"
        "  1. Windows (Scoop, já disponível):   scoop install tectonic\n"
        "  2. Windows (Winget / MiKTeX):        winget install MiKTeX.MiKTeX\n"
        "  3. Docker Desktop (já instalado):    inicie o Docker Desktop e rode:\n"
        "                                       python compilar_relatorio.py --engine docker\n"
        "  4. Linux / WSL (Ubuntu/Debian):      sudo apt update && sudo apt install texlive-full\n",
        file=sys.stderr,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compila o relatório LaTeX (context/relatorio.tex) e gera o PDF correspondente.",
    )
    parser.add_argument(
        "--tex",
        default="context/relatorio.tex",
        help="Caminho do arquivo .tex (padrão: context/relatorio.tex).",
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "pdflatex", "tectonic", "wsl", "docker"),
        default="auto",
        help="Motor de compilação LaTeX (padrão: auto).",
    )
    parser.add_argument(
        "--docker-image",
        default="texlive/texlive:latest",
        help="Imagem Docker usada com --engine docker (padrão: texlive/texlive:latest).",
    )
    parser.add_argument(
        "--manter-aux",
        action="store_true",
        help="Mantém arquivos auxiliares (.aux, .bbl, .log, etc.) após o sucesso.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada CLI para compilação do relatório."""
    args = _parse_args(argv)
    project_root = Path(__file__).resolve().parent
    tex_path = Path(args.tex)
    if not tex_path.is_absolute():
        tex_path = (project_root / tex_path).resolve()

    if not tex_path.is_file():
        print(f"Erro: arquivo LaTeX não encontrado em '{tex_path}'.", file=sys.stderr)
        return 1

    motor = _detectar_motor_auto(tex_path) if args.engine == "auto" else args.engine
    if motor is None:
        _imprimir_instrucoes_instalacao()
        return 1

    print(f"Compilando '{tex_path.relative_to(project_root)}' com motor '{motor}'...")
    try:
        if motor == "pdflatex":
            _compilar_pdflatex(tex_path)
        elif motor == "tectonic":
            _compilar_tectonic(tex_path)
        elif motor == "wsl":
            _compilar_wsl(tex_path)
        elif motor == "docker":
            _compilar_docker(tex_path, project_root, args.docker_image)
    except Exception as exc:
        print(f"\nErro na compilação: {exc}", file=sys.stderr)
        log_path = tex_path.with_suffix(".log")
        if log_path.is_file():
            print(f"Consulte o log detalhado em: {log_path}", file=sys.stderr)
        return 1

    pdf_path = tex_path.with_suffix(".pdf")
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        print(f"Erro: PDF esperado não foi gerado em '{pdf_path}'.", file=sys.stderr)
        return 1

    if not args.manter_aux:
        removidos = _limpar_auxiliares(tex_path)
        print(f"Arquivos auxiliares removidos: {removidos}")

    tamanho_kb = pdf_path.stat().st_size / 1024.0
    paginas = _contar_paginas_pdf(pdf_path)
    info_paginas = f"{paginas} páginas" if paginas is not None else "páginas não detectadas"
    print(f"PDF gerado com sucesso: {pdf_path} ({tamanho_kb:.1f} KB | {info_paginas})")

    if paginas is not None and paginas > LIMITE_PAGINAS:
        print(
            f"AVISO: o PDF possui {paginas} páginas, acima do limite recomendado de {LIMITE_PAGINAS} páginas.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
