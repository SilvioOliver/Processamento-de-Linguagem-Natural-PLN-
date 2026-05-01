# 🧠 Processamento de Linguagem Natural — Classificação de Sentimentos

Projeto de Deep Learning para classificar textos em **6 categorias de sentimento** utilizando uma Rede Neural Totalmente Conectada (FCNN) treinada com vetorização TF-IDF.

---

## 🎯 Objetivo

Construir um modelo de PLN capaz de identificar o sentimento predominante em uma frase em inglês, classificando-a em uma das seguintes categorias:

| Classe | Sentimento | Emoji |
|--------|-----------|-------|
| `joy` | Alegria | 😄 |
| `sadness` | Tristeza | 😢 |
| `anger` | Raiva | 😡 |
| `fear` | Medo | 😨 |
| `love` | Amor | ❤️ |
| `surprise` | Surpresa | 😮 |

---

## 🗂️ Estrutura do Projeto

```
📦 projeto-pln/
├── 📓 ProcessamentoLinguagemNatural_MELHORADO.ipynb   # Notebook principal
├── 📄 dados_treino_en.csv                             # Dataset de treino
├── 📄 dados_teste_en.csv                              # Dataset de teste
├── 🤖 modelo.keras                                    # Modelo treinado (gerado ao executar)
├── 📊 distribuicao_sentimentos.png                    # Gráfico EDA
├── 📊 lr_schedule.png                                 # Gráfico do LR Scheduler
├── 📊 curvas_treinamento.png                          # Loss e Acurácia por época
├── 📊 matriz_confusao.png                             # Heatmap de confusão
├── 📊 metricas_por_classe.png                         # Precision / F1 / Recall
├── 📊 probabilidades_deploy.png                       # Probabilidades no deploy
├── 📊 confianca_previsoes.png                         # Confiança por previsão
└── 📝 README.md                                       # Este arquivo
```

---

## 🔄 Pipeline do Projeto

```
Dados Brutos (CSV)
      │
      ▼
Pré-processamento (spaCy)
  ├─ Tokenização
  ├─ Lematização
  └─ Remoção de Stopwords
      │
      ▼
Vetorização TF-IDF
  ├─ fit_transform → Treino
  └─ transform     → Teste (sem data leakage)
      │
      ▼
Balanceamento de Classes
  └─ compute_class_weight (pesos por classe)
      │
      ▼
Divisão Treino / Validação (80% / 20%)
      │
      ▼
FCNN (Fully Connected Neural Network)
  ├─ Input → 4096 → 2048 → 1024 → 64 → 6 (Softmax)
  ├─ Ativação: SELU + inicializador LeCun Normal
  └─ Regularização: L2 + Early Stopping + LR Decay
      │
      ▼
Avaliação (Acurácia, F1, Matriz de Confusão)
      │
      ▼
Deploy (Inferência em novas frases)
```

---

## 🏗️ Arquitetura da Rede Neural

```
Input (n_features TF-IDF)
        │
   Dense(4096, SELU, L2)
        │
   Dense(2048, SELU, L2)
        │
   Dense(1024, SELU, L2)
        │
    Dense(64, SELU)
        │
   Dense(6, Softmax)   ← saída: probabilidade por sentimento
```

**Por que SELU?**
A ativação SELU (Scaled Exponential Linear Unit) possui propriedades de auto-normalização, reduzindo a necessidade de Batch Normalization em redes profundas fully connected.

---

## ⚙️ Configuração e Instalação

### Pré-requisitos

- Python 3.8+
- Jupyter Notebook ou JupyterLab

### Instalação das dependências

```bash
pip install tensorflow spacy scikit-learn pandas numpy matplotlib seaborn
python -m spacy download en_core_web_md
```

### Executando o projeto

```bash
jupyter notebook ProcessamentoLinguagemNatural_MELHORADO.ipynb
```

Execute as células em ordem sequencial. O modelo treinado será salvo automaticamente como `modelo.keras`.

---

## 📊 Resultados Esperados

O modelo é avaliado com as seguintes métricas no conjunto de teste:

- **Acurácia**: percentual de previsões corretas
- **Precision**: dentre as previsões de uma classe, quantas estavam corretas
- **Recall**: dentre os exemplos reais de uma classe, quantos foram identificados
- **F1-Score**: média harmônica entre Precision e Recall

A **Matriz de Confusão** (absoluta e normalizada) permite identificar quais pares de sentimentos o modelo confunde com mais frequência.

---

## 🚀 Deploy — Usando o Modelo Treinado

```python
from tensorflow.keras.models import load_model
import joblib  # se tiver serializado o tfidf e le

# Carrega artefatos
modelo   = load_model('modelo.keras')

# Nova frase
frase = "I feel so happy today!"
frase_processada = processa_texto(frase)          # pré-processamento
frase_tfidf      = tfidf.transform([frase_processada])
frase_array      = frase_tfidf.toarray()

# Previsão
probs       = modelo.predict(frase_array)
sentimento  = le.inverse_transform([probs.argmax()])
confianca   = probs.max() * 100

print(f"Sentimento: {sentimento[0]} ({confianca:.1f}% de confiança)")
```

---

## 🛠️ Tecnologias Utilizadas

| Biblioteca | Versão recomendada | Uso |
|---|---|---|
| TensorFlow / Keras | 2.x+ | Construção e treino da rede neural |
| spaCy | 3.x+ | Pré-processamento de texto (NLP) |
| scikit-learn | 1.x+ | TF-IDF, Label Encoding, métricas |
| NumPy | 1.x+ | Operações matriciais |
| pandas | 2.x+ | Manipulação de dados |
| Matplotlib | 3.x+ | Visualizações |
| Seaborn | 0.12+ | Heatmaps e gráficos avançados |

---

## 💡 Próximos Passos Sugeridos

- **Embeddings pré-treinados**: substituir TF-IDF por BERT ou DistilBERT para capturar contexto semântico
- **Data Augmentation**: técnicas como back-translation para aumentar dados de classes minoritárias
- **Validação cruzada (k-fold)**: avaliação mais robusta do desempenho do modelo
- **API REST**: empacotar o modelo em uma API com FastAPI ou Flask para consumo externo
- **Multilíngue**: adaptar o pipeline para português usando `pt_core_news_md` do spaCy

---

## 📄 Licença

Este projeto é de uso educacional e está disponível sob a licença MIT.
