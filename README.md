# Previsão de Correntes Marítimas Superficiais no Litoral do RN utilizando Transformers (PatchTST) e LSTM

Projeto da Unidade III — Disciplina: **Aprendizado Profundo 2026.2** (UFRN).

---

## 1. Introdução

Este trabalho investiga a capacidade de arquiteturas de Deep Learning baseadas em **Atenção (PatchTST)** e **Redes Recorrentes (LSTM)** na previsão de curto prazo (horizonte de 6 horas) das componentes horizontais das correntes marítimas superficiais totais (`utotal` e `vtotal`) em um ponto oceânico adjacente ao litoral de **Natal/RN** (`Latitude: -5.75°`, `Longitude: -34.75°`).

**Pergunta de pesquisa:**  
> Em que medida uma arquitetura baseada em Transformer (**PatchTST**), alimentada por séries temporais oceanográficas e variáveis meteorológicas (vento a 10m), supera redes recorrentes clássicas (**LSTM**) e modelos de referência (**Persistência**) na previsão de velocidade e direção das correntes superficiais?

---

## 2. Desenvolvimento e Técnicas Utilizadas

### 2.1 Dados e Região de Estudo
- **Localização:** `Latitude -5.75°`, `Longitude -34.75°` (~35 km a leste de Natal/RN, evitando contaminação de máscara terra-mar nas grades do Copernicus e do ERA5).
- **Período:** `01/11/2023` a `31/10/2026` (frequência horária, UTC).
- **Fontes:**
  - **Copernicus Marine Service (`cmems_mod_glo_phy_anfc_merged-uv_PT1H-i`):** componentes totais de corrente superficial `utotal` (leste-oeste) e `vtotal` (norte-sul), resolução de `1/12°`.
  - **ERA5 (`reanalysis-era5-single-levels-timeseries`):** vento a 10m (`u10`, `v10`), pressão ao nível do mar (`msl`) e temperatura da superfície do mar (`sst`), resolução de `0,25°`.

### 2.2 Pré-processamento e Prevenção de Vazamento (*Data Leakage*)
- Sincronização horária em UTC via junção interna (*inner join*) entre Copernicus e ERA5.
- Divisão estritamente cronológica: **70% treino / 15% validação / 15% teste**.
- Normalização (`StandardScaler`) ajustada **exclusivamente no conjunto de treino**.
- Janela deslizante: **72 horas** de histórico como entrada → previsão direta das **6 horas futuras** (`+1h` a `+6h`) sem uso de vento futuro.

### 2.3 Modelos Comparados
1. **Persistência:** baseline simples onde $\hat{y}_{t+h} = y_t$.
2. **LSTM (`LSTMForecaster`):** 2 camadas LSTM empilhadas (`hidden_size=128`, `dropout=0.2`), avaliada apenas com correntes e com correntes + vento.
3. **PatchTST (`PatchTSTForecaster`):** Transformer baseado em *patches* contínuos de 6 horas (`patch_len=6`, `stride=6`, 12 *patches*, `d_model=64`, `nhead=4`, 3 camadas de *TransformerEncoder*), avaliado apenas com correntes e com correntes + vento.

### 2.4 Métricas de Avaliação
- **MAE** e **RMSE** das componentes `utotal` e `vtotal` (m/s).
- **MAE da velocidade resultante** ($\sqrt{U^2 + V^2}$).
- **Erro angular médio** (graus) entre os vetores previsto e observado.

---

## 3. Estrutura do Repositório

- `data/raw/`: dados originais (Copernicus `.nc` e ERA5 `.csv`).
- `data/processed/`: série horária unificada (`merged_rn_2023_2026.csv`).
- `src/preprocess.py`: leitura, inspeção, alinhamento UTC e exportação da base limpa.
- `src/dataset.py`: divisão cronológica, normalização sem vazamento e janelas `72h → 6h`.
- `src/models.py`: implementações em PyTorch da `LSTMForecaster` e `PatchTSTForecaster`.
- `src/metrics.py`: cálculo de MAE, RMSE, erro de velocidade e erro angular por horizonte.
- `src/train.py`: treinamento, *early stopping*, avaliação e salvamento dos resultados.
- `src/evaluate_plots.py`: geração automática das figuras em `results/figures/`.
- `npad_job.sh`: script Slurm para execução na GPU do NPAD/UFRN.

---

## 4. Como Executar no NPAD (UFRN)

1. Enviar o projeto para o NPAD:
   - `scp -P4422 -r . SEU_LOGIN@sc2.npad.ufrn.br:~/unidade3-deeplearning`
2. Acessar o NPAD via SSH:
   - `ssh -p4422 SEU_LOGIN@sc2.npad.ufrn.br`
3. Submeter o job na fila com GPU:
   - `cd ~/unidade3-deeplearning`
   - `sbatch npad_job.sh`
4. Acompanhar a execução (`squeue -u $USER`) e baixar a pasta `results/` de volta para o seu computador.

---

## 5. Resultados

*(Seção a ser preenchida após a execução dos experimentos no NPAD com a tabela comparativa `results/metrics_overall.csv` e as figuras geradas em `results/figures/`.)*

---

## 6. Referências Principais

- Barreto, F. T. C. et al. *Convolutional Long Short-Term Memory Neural Network for Spatiotemporal Forecasting of Surface Currents from HF-Radar*. Ocean Modelling, v. 201, 2026. DOI: `10.1016/j.ocemod.2026.102711`.
- Immas, A.; Do, N.; Alam, M.-R. *Real-time in situ prediction of ocean currents*. Ocean Engineering, 2021. DOI: `10.1016/j.oceaneng.2021.108922`.
- Nie, Y. et al. *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST)*. ICLR, 2023.
