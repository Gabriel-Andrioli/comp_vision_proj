# Relações diretas para explorar e discutir nas propostas

Como o trabalho exige experimentos controlados (alterar 1 fator por vez, todos padronizados em **30 épocas**, split fixo 45k/5k e `seed=42`), os contrastes principais para gráficos e tabelas do relatório são:

- **Estabilização e velocidade de convergência:** `01_baseline.sh` vs `02_proposta_batchnorm.sh` — isola o efeito da `BatchNorm2d` nas curvas de perda e acurácia.

- **Controle de overfitting:** `02_proposta_batchnorm.sh` vs `03_proposta_dropout.sh` (e opcionalmente um teste com `--no-data-augmentation`) — evidencia diretamente o fechamento do gap entre treino e validação.

- **Capacidade vs eficiência (parâmetros vs acurácia):** `03_proposta_dropout.sh` vs `04_proposta_profunda_residual.sh` — mostra como concentrar parâmetros nas camadas convolucionais + GAP + conexões residuais rende muito mais do que concentrá-los na camada FC.

- **Custo computacional sem ganho proporcional:** `04_proposta_profunda_residual.sh` vs `05_proposta_kernel5.sh` — demonstra na prática por que arquiteturas modernas preferem kernels 3×3 empilhados em vez de 5×5 (muito mais parâmetros e ms/imagem para ganho pequeno ou nulo).

- **Efeito isolado da ativação GELU:** `04_proposta_profunda_residual.sh` (ReLU + Adam) vs `07_proposta_gelu.sh` (GELU + Adam, mantendo `lr=1e-3`, `weight_decay=1e-4` e 30 épocas) — mede o impacto isolado da transição suave da GELU no fluxo de gradientes e na acurácia de validação.

- **Efeito isolado do otimizador SGD + Nesterov:** `04_proposta_profunda_residual.sh` (ReLU + Adam) vs `08_proposta_sgd.sh` (ReLU + SGD `lr=0.05`, `momentum=0.9`, `nesterov=True`, `weight_decay=5e-4`, 30 épocas) — contrasta a velocidade de convergência inicial do Adam contra a generalização em mínimos mais planos do SGD com cosine annealing.

- **Sinergia combinada (GELU + SGD) em 30 épocas:** `07_proposta_gelu.sh` e `08_proposta_sgd.sh` vs `06_proposta_gelu_sgd.sh` — verifica se a combinação GELU + SGD supera cada modificação isolada na mesma janela padronizada de 30 épocas.
