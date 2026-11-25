3. Relações diretas boas para explorar e discutir nas propostas

Como o trabalho exige experimentos controlados (mudar 1 fator por vez) e discussão dos porquês, os contrastes mais ricos para gerar gráficos e tabelas no relatório são:

Estabilização e velocidade de convergência: 01_baseline.sh vs 02_proposta_batchnorm.sh — isola o efeito da BatchNorm2d nas curvas de perda/acurácia.

Controle de overfitting: comparar 02_proposta_batchnorm.sh vs 03_proposta_dropout.sh (e opcionalmente um teste com --no-data-augmentation) — evidencia diretamente o fechamento do gap entre curva de treino e curva de validação.

Capacidade vs eficiência (parâmetros vs acurácia): 03_proposta_dropout.sh vs 04_proposta_profunda_residual.sh — mostra como concentrar parâmetros nas camadas convolucionais + GAP + conexões residuais rende muito mais do que concentrá-los na camada FC.

Custo computacional sem ganho proporcional: 04_proposta_profunda_residual.sh vs 05_proposta_kernel5.sh — demonstra na prática por que arquiteturas modernas preferem kernels 3×3 empilhados em vez de 5×5 (muito mais parâmetros e ms/imagem para ganho pequeno ou nulo).

Generalização por otimização/ativação: 04_proposta_profunda_residual.sh (ReLU + Adam) vs 06_proposta_gelu_sgd.sh (GELU + SGD + weight_decay=5e-4) — bom contraste entre velocidade de convergência inicial vs acurácia final na validação (e, se quiser isolar ainda mais no relatório, dá para separar em um shell só mudando GELU e outro só mudando SGD).