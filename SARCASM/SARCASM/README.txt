1) NLP Intent Classification Project (SARCASM – Sentence Analisys and Recognition via Context-Aware Sequence Modelling)

This project addresses intent classification in textual data using NLP techniques and deep learning models. It compares three different embedding strategies: GloVe, FastText, and BERT.

2) Dataset

- Name: intent_classification
- Source: HuggingFace
- URL: https://huggingface.co/datasets/Bhuvaneshwari/intent_classification/resolve/main/test.csv

3) Environment Setup

Required Python packages:

```bash
pip install gensim, numpy, tensorflow, sentence-transformers, matplotlib and seaborn
```

4) Preprocessing Steps

1. Removal of stopwords using NLTK.
2. Filtering of infrequent intent classes (retaining only the top 7 by frequency).
3. Lowercasing of all text entries.
4. Data exploration including:
   - Class distribution
   - Word frequency analysis and visualization (WordCloud)
   - Sentence length distribution

5) Text Representation

- Tokenization and padding (maximum length set to 12 tokens)
- Label encoding of intent classes
- Train-validation-test splitting using stratified sampling

6) Embedding Methods

### GloVe

- Pre-trained embeddings (50 dimensions) from Stanford
- Static embedding matrix constructed for model input
- Integrated into an LSTM model

### FastText

- Pre-trained embeddings (300 dimensions) from Facebook AI
- Supports out-of-vocabulary words
- Integrated into an LSTM model

### BERT

- Sentence embeddings using the `all-MiniLM-L6-v2` model from `sentence-transformers`
- Input passed to a dense neural network

7) Model Architectures

Two distinct model structures were employed:

- `build_lstm_model`: for GloVe and FastText, uses an embedding layer followed by LSTM and dense layers
- `build_BERT_model`: for BERT, uses a fully connected architecture

All models use the following configuration (to ensurea fair evaluation) :


loss = 'sparse_categorical_crossentropy'
optimizer = 'adam'
metrics = ['accuracy']


8) Evaluation(+ 'sandbox')

1. Inference on a sample sentence: "whats the weather like tomorrow"
2. Prediction on the test dataset
3. Performance evaluation using weighted F1-score
4. Visualization through confusion matrices

9) Results

Models are compared based on:

- Accuracy
- Weighted F1 Score
- Confusion Matrix


10) Conclusion

The project provides a comparative analysis of three popular NLP embedding methods for intent classification:

- GloVe and FastText yield competitive performance using LSTM networks.
- BERT-based embeddings demonstrate strong performance using a simpler dense network architecture.