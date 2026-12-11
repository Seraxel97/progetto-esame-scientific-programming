# Classificazione binaria sul dataset Breast Cancer
### Regressione Logistica vs SVM vs rete neurale MLP

**Corso:** Scientific Programming
**Autore:** Samuele Losio

## 1) Cosa fa il progetto
Il programma esegue una pipeline completa di classificazione binaria su dati tabellari:

1. Carica il dataset **Breast Cancer Wisconsin** (incluso in scikit-learn): 569 campioni, 30 feature, 2 classi.
2. Divide i dati in **train (64%) / validation (16%) / test (20%)** con split **stratificato**, cioè con le stesse proporzioni di classi in ogni insieme.
3. Standardizza le feature con **StandardScaler**:
   - `fit` SOLO sul train (evita il data leakage);
   - `transform` su validation e test.
4. Allena e confronta tre modelli:
   - **Regressione Logistica** (baseline lineare);
   - **SVM** con kernel RBF;
   - **MLP** (rete neurale con un layer nascosto) con **early stopping** sulla validation.
5. Valuta i modelli sul test, stampa una tabella di confronto e salva parametri e metriche in `results/risultati.json`.

Nota sulle etichette:
- `0 = maligno`, `1 = benigno`;
- in tutte le metriche la **classe positiva è 1** (benigno).

## 2) Struttura dei file
| File | Descrizione |
|---|---|
| `main.py` | Programma completo in un unico file, diviso in 14 sezioni titolate e commentate riga per riga |
| `RUN.ipynb` | Notebook con lo stesso codice, una spiegazione per ogni sezione e i risultati già eseguiti |
| `requirements.txt` | Librerie necessarie |

## 3) Requisiti
- Python 3.10 o superiore
- numpy, scikit-learn, torch (e Jupyter per il notebook)

## 4) Come eseguire

**Notebook (consigliato)**
Aprire `RUN.ipynb` con Jupyter, VS Code o Google Colab ed eseguire tutte le celle ("Run All").
La prima cella installa le librerie se mancano.

**Script**
```bash
pip install -r requirements.txt
python main.py
```

Il dataset è incluso in scikit-learn, quindi non servono file esterni. L'esecuzione richiede pochi secondi.

## 5) Risultati sul test set (114 campioni)
| Metrica | LogReg | SVM | MLP |
|---|---|---|---|
| Accuracy | **0.9825** | 0.9737 | 0.9561 |
| Precision | **0.9861** | 0.9726 | 0.9855 |
| Recall | **0.9861** | **0.9861** | 0.9444 |
| F1 | **0.9861** | 0.9793 | 0.9645 |
| AUC-ROC | **0.9957** | 0.9940 | 0.9950 |

Il modello più semplice, la Regressione Logistica, è il migliore su tutte le metriche: le due classi sono quasi linearmente separabili e, con pochi dati, i modelli più complessi non portano vantaggi.
