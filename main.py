# =============================================================================
# main.py
# Progetto di Scientific Programming
# Classificazione binaria sul dataset Breast Cancer
# Modelli: Regressione Logistica (baseline), SVM, rete neurale MLP
# Autore: Samuele Losio
#
# Struttura del programma:
#    0. Librerie
#    1. Parametri e riproducibilita'
#    2. Caricamento del dataset
#    3. Divisione train / validation / test
#    4. Standardizzazione delle feature
#    5. Funzione per calcolare le metriche
#    6. Modello 1: Regressione Logistica (baseline)
#    7. Modello 2: SVM
#    8. Modello 3: MLP - architettura
#    9. Modello 3: MLP - preparazione dei dati
#   10. Modello 3: MLP - training con early stopping
#   11. Modello 3: MLP - valutazione sul test
#   12. Confronto finale tra i tre modelli
#   13. Salvataggio dei risultati in JSON
#
# Esecuzione: python main.py
# =============================================================================


# -----------------------------------------------------------------------------
# 0. LIBRERIE
# -----------------------------------------------------------------------------

import copy  # serve per fare una copia indipendente dei pesi migliori della MLP
import json  # serve per salvare i risultati in un file JSON
import os  # serve per creare la cartella dei risultati

import numpy as np  # libreria per array e calcoli numerici
import torch  # libreria per costruire e allenare reti neurali
import torch.nn as nn  # contiene i layer e le loss delle reti neurali
from torch.utils.data import DataLoader, TensorDataset  # dividono i dati in mini-batch

from sklearn.datasets import load_breast_cancer  # dataset gia' incluso in scikit-learn
from sklearn.model_selection import train_test_split  # divide i dati in sottoinsiemi
from sklearn.preprocessing import StandardScaler  # porta le feature a media 0 e std 1
from sklearn.linear_model import LogisticRegression  # modello baseline: regressione logistica
from sklearn.svm import SVC  # classificatore Support Vector Machine
from sklearn.metrics import accuracy_score  # percentuale di predizioni corrette
from sklearn.metrics import precision_score  # affidabilita' delle predizioni positive
from sklearn.metrics import recall_score  # quanti positivi reali vengono trovati
from sklearn.metrics import f1_score  # media armonica tra precision e recall
from sklearn.metrics import roc_auc_score  # area sotto la curva ROC
from sklearn.metrics import confusion_matrix  # tabella con errori e predizioni corrette


# -----------------------------------------------------------------------------
# 1. PARAMETRI E RIPRODUCIBILITA'
# -----------------------------------------------------------------------------

# Tengo tutti i parametri in un unico punto, cosi' si possono cambiare facilmente.

SEED = 42  # numero fisso per ottenere sempre gli stessi risultati
TEST_SIZE = 0.2  # quota dei dati usata come test (20%)
VAL_SIZE = 0.2  # quota dei dati rimanenti usata come validation (20% dell'80% = 16%)
HIDDEN = 32  # numero di neuroni nel layer nascosto della MLP
DROPOUT = 0.1  # percentuale di neuroni spenti a caso durante il training
LR = 0.001  # learning rate: quanto grandi sono i passi di aggiornamento dei pesi
BATCH_SIZE = 64  # numero di campioni usati per ogni aggiornamento dei pesi
EPOCHS = 100  # numero massimo di passate complete sui dati di training
CARTELLA_RISULTATI = "results"  # cartella in cui salvo il file con le metriche

torch.manual_seed(SEED)  # fisso il seed di PyTorch (pesi iniziali e shuffle)
np.random.seed(SEED)  # fisso il seed di NumPy


# -----------------------------------------------------------------------------
# 2. CARICAMENTO DEL DATASET
# -----------------------------------------------------------------------------

# Il dataset ha 569 campioni, 30 feature numeriche e 2 classi:
# 0 = maligno, 1 = benigno.

dati = load_breast_cancer()  # carico il dataset
X = dati.data.astype(np.float32)  # matrice delle feature (569 righe, 30 colonne)
y = dati.target  # vettore delle etichette (0 o 1)

print("Campioni:", X.shape[0], "| Feature:", X.shape[1])  # dimensioni del dataset
print("Maligni (0):", np.sum(y == 0), "| Benigni (1):", np.sum(y == 1))  # quanti per classe


# -----------------------------------------------------------------------------
# 3. DIVISIONE TRAIN / VALIDATION / TEST
# -----------------------------------------------------------------------------

# Train (64%): per allenare i modelli.
# Validation (16%): per scegliere l'epoca migliore della MLP.
# Test (20%): usato solo alla fine per la valutazione.
# stratify mantiene la stessa proporzione delle classi in ogni insieme.

X_temp, X_test, y_temp, y_test = train_test_split(  # primo split: separo il test
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y  # 20% dei dati va nel test
)
X_train, X_val, y_train, y_val = train_test_split(  # secondo split: separo la validation
    X_temp, y_temp, test_size=VAL_SIZE, random_state=SEED, stratify=y_temp  # 20% del resto
)

print("Train:", len(X_train), "| Validation:", len(X_val), "| Test:", len(X_test))  # controllo


# -----------------------------------------------------------------------------
# 4. STANDARDIZZAZIONE DELLE FEATURE
# -----------------------------------------------------------------------------

# Le feature hanno scale molto diverse (es. area ~500, smoothness ~0.1).
# Calcolo media e deviazione standard SOLO sul train, per evitare
# che informazioni di validation e test entrino nel training (data leakage).

scaler = StandardScaler()  # creo lo standardizzatore
X_train = scaler.fit_transform(X_train)  # calcolo media/std sul train e lo trasformo
X_val = scaler.transform(X_val)  # trasformo la validation con media/std del train
X_test = scaler.transform(X_test)  # trasformo il test con media/std del train


# -----------------------------------------------------------------------------
# 5. FUNZIONE PER CALCOLARE LE METRICHE
# -----------------------------------------------------------------------------

# La stessa funzione viene usata per tutti i modelli, cosi' non ripeto codice.
# Classe positiva = 1 (benigno).

def calcola_metriche(nome, y_vero, y_pred, y_punteggio):  # etichette vere, predette e punteggi
    cm = confusion_matrix(y_vero, y_pred)  # righe = classe vera, colonne = classe predetta
    risultati = {  # dizionario con tutte le metriche
        "accuracy": float(accuracy_score(y_vero, y_pred)),  # predizioni corrette sul totale
        "precision": float(precision_score(y_vero, y_pred)),  # predetti benigni corretti
        "recall": float(recall_score(y_vero, y_pred)),  # dei benigni reali, quanti ne trovo
        "f1": float(f1_score(y_vero, y_pred)),  # equilibrio tra precision e recall
        "auc": float(roc_auc_score(y_vero, y_punteggio)),  # separazione delle classi (1 = perfetta)
        "confusion_matrix": cm.tolist(),  # matrice convertita in lista (per salvarla in JSON)
    }

    print("\nRisultati", nome)  # titolo del blocco di risultati
    for metrica in ["accuracy", "precision", "recall", "f1", "auc"]:  # scorro le metriche
        print(f"  {metrica:<10} {risultati[metrica]:.4f}")  # stampo nome e valore con 4 decimali
    print(f"  Veri negativi (maligni corretti):   {cm[0, 0]}")  # maligni riconosciuti
    print(f"  Falsi positivi (maligni -> benigni): {cm[0, 1]}")  # errore piu' grave in clinica
    print(f"  Falsi negativi (benigni -> maligni): {cm[1, 0]}")  # benigni scambiati per maligni
    print(f"  Veri positivi (benigni corretti):   {cm[1, 1]}")  # benigni riconosciuti

    return risultati  # restituisco le metriche per il confronto finale


# -----------------------------------------------------------------------------
# 6. MODELLO 1: REGRESSIONE LOGISTICA (BASELINE)
# -----------------------------------------------------------------------------

# La baseline e' un modello semplice usato come termine di paragone:
# se un modello piu' complesso non la supera, la complessita' non serve.
# La regressione logistica separa le classi con un iperpiano (modello lineare)
# e restituisce la probabilita' della classe 1.

logreg = LogisticRegression(max_iter=5000)  # max_iter alto per essere sicuro che converga
logreg.fit(X_train, y_train)  # alleno il modello sui dati di train

logreg_pred = logreg.predict(X_test)  # classe predetta (0 o 1) per ogni campione di test
logreg_prob = logreg.predict_proba(X_test)[:, 1]  # probabilita' della classe 1 (benigno)

metriche_logreg = calcola_metriche("LogReg", y_test, logreg_pred, logreg_prob)  # valuto LogReg


# -----------------------------------------------------------------------------
# 7. MODELLO 2: SVM
# -----------------------------------------------------------------------------

# La SVM cerca la frontiera che separa le classi con il margine piu' ampio.
# Kernel RBF: permette frontiere curve (non lineari).
# C = 1.0: valore standard, bilancia ampiezza del margine ed errori sul train.
# Per l'AUC non servono probabilita': basta un punteggio che ordini i campioni.
# Uso quindi decision_function, cioe' la distanza (con segno) dalla frontiera.

svm = SVC(kernel="rbf", C=1.0)  # creo la SVM
svm.fit(X_train, y_train)  # alleno la SVM sui dati di train

svm_pred = svm.predict(X_test)  # classe predetta (0 o 1) per ogni campione di test
svm_score = svm.decision_function(X_test)  # punteggio: piu' alto = piu' probabile benigno

metriche_svm = calcola_metriche("SVM", y_test, svm_pred, svm_score)  # valuto la SVM


# -----------------------------------------------------------------------------
# 8. MODELLO 3: MLP - ARCHITETTURA
# -----------------------------------------------------------------------------

# Rete con un solo layer nascosto: 30 input -> 32 neuroni -> 1 output.
# ReLU rende la rete non lineare, Dropout riduce l'overfitting.
# L'output e' un logit (numero reale), che trasformo in probabilita' con la sigmoide.

class MLP(nn.Module):  # la mia rete eredita da nn.Module, la classe base di PyTorch

    def __init__(self, n_input):  # costruttore: riceve il numero di feature
        super().__init__()  # inizializzo la classe base (obbligatorio in PyTorch)
        self.rete = nn.Sequential(  # i layer vengono eseguiti uno dopo l'altro
            nn.Linear(n_input, HIDDEN),  # layer nascosto: 30 feature -> 32 neuroni
            nn.ReLU(),  # attivazione: max(0, x)
            nn.Dropout(DROPOUT),  # spegne a caso il 10% dei neuroni (solo in training)
            nn.Linear(HIDDEN, 1),  # layer di output: 32 neuroni -> 1 logit
        )

    def forward(self, x):  # definisce come i dati attraversano la rete
        return self.rete(x).squeeze(1)  # tolgo la dimensione inutile: (batch, 1) -> (batch,)


# -----------------------------------------------------------------------------
# 9. MODELLO 3: MLP - PREPARAZIONE DEI DATI
# -----------------------------------------------------------------------------

# PyTorch lavora con tensori, non con array NumPy: li converto.
# Le etichette devono essere float perche' la loss lo richiede.

X_train_t = torch.tensor(X_train, dtype=torch.float32)  # feature di train come tensore
y_train_t = torch.tensor(y_train, dtype=torch.float32)  # etichette di train come tensore
X_val_t = torch.tensor(X_val, dtype=torch.float32)  # feature di validation come tensore
y_val_t = torch.tensor(y_val, dtype=torch.float32)  # etichette di validation come tensore
X_test_t = torch.tensor(X_test, dtype=torch.float32)  # feature di test come tensore

train_loader = DataLoader(  # divide il train in mini-batch
    TensorDataset(X_train_t, y_train_t),  # unisce feature ed etichette
    batch_size=BATCH_SIZE,  # 64 campioni per batch
    shuffle=True,  # mescola i dati a ogni epoca
)


# -----------------------------------------------------------------------------
# 10. MODELLO 3: MLP - TRAINING CON EARLY STOPPING
# -----------------------------------------------------------------------------

# A ogni epoca: alleno sui mini-batch, poi misuro la loss sulla validation.
# Salvo i pesi dell'epoca con la validation loss piu' bassa (early stopping):
# cosi' evito di usare una rete che ha iniziato a fare overfitting.

mlp = MLP(n_input=X_train.shape[1])  # creo la rete con 30 input
ottimizzatore = torch.optim.Adam(mlp.parameters(), lr=LR)  # Adam aggiorna i pesi
funzione_loss = nn.BCEWithLogitsLoss()  # sigmoide + binary cross-entropy in un'unica funzione

miglior_loss = float("inf")  # parto da infinito: qualsiasi loss sara' migliore
migliori_pesi = None  # qui salvero' i pesi migliori
miglior_epoca = 0  # qui salvero' il numero dell'epoca migliore

print("\nTraining MLP")  # titolo della fase di training
for epoca in range(1, EPOCHS + 1):  # ciclo sulle epoche, da 1 a 100

    # fase di training
    mlp.train()  # modalita' training: il dropout e' attivo
    for X_batch, y_batch in train_loader:  # scorro i mini-batch
        loss = funzione_loss(mlp(X_batch), y_batch)  # forward pass e calcolo dell'errore
        ottimizzatore.zero_grad()  # azzero i gradienti del batch precedente
        loss.backward()  # backpropagation: calcolo i gradienti
        ottimizzatore.step()  # aggiorno i pesi

    # fase di validation
    mlp.eval()  # modalita' valutazione: il dropout e' spento
    with torch.no_grad():  # non servono gradienti, solo la predizione
        loss_val = funzione_loss(mlp(X_val_t), y_val_t).item()  # loss su tutta la validation

    if epoca % 10 == 0:  # stampo i progressi ogni 10 epoche
        print(f"  Epoca {epoca:3d} | loss validation: {loss_val:.4f}")  # andamento del training

    # early stopping: tengo i pesi migliori
    if loss_val < miglior_loss:  # se questa epoca e' la migliore finora
        miglior_loss = loss_val  # aggiorno il record
        miglior_epoca = epoca  # ricordo quale epoca era
        migliori_pesi = copy.deepcopy(mlp.state_dict())  # copia indipendente dei pesi

print(f"  Epoca migliore: {miglior_epoca} (loss validation {miglior_loss:.4f})")  # riepilogo


# -----------------------------------------------------------------------------
# 11. MODELLO 3: MLP - VALUTAZIONE SUL TEST
# -----------------------------------------------------------------------------

mlp.load_state_dict(migliori_pesi)  # ricarico i pesi dell'epoca migliore
mlp.eval()  # modalita' valutazione: dropout spento

with torch.no_grad():  # nessun gradiente in fase di test
    mlp_prob = torch.sigmoid(mlp(X_test_t)).numpy()  # logit -> probabilita' -> array NumPy

mlp_pred = (mlp_prob >= 0.5).astype(int)  # soglia 0.5: probabilita' -> classe 0 o 1

metriche_mlp = calcola_metriche("MLP", y_test, mlp_pred, mlp_prob)  # valuto la MLP


# -----------------------------------------------------------------------------
# 12. CONFRONTO FINALE TRA I TRE MODELLI
# -----------------------------------------------------------------------------

# Per ogni metrica stampo il valore dei tre modelli e indico il migliore.

risultati = {  # raccolgo le metriche dei tre modelli in un unico dizionario
    "LogReg": metriche_logreg,  # metriche della regressione logistica
    "SVM": metriche_svm,  # metriche della SVM
    "MLP": metriche_mlp,  # metriche della rete neurale
}

print("\nConfronto finale")  # titolo della tabella
print(f"{'Metrica':<10} {'LogReg':>8} {'SVM':>8} {'MLP':>8}  Migliore")  # intestazione
for metrica in ["accuracy", "precision", "recall", "f1", "auc"]:  # scorro le metriche
    valori = {nome: risultati[nome][metrica] for nome in risultati}  # valore di ogni modello
    massimo = max(valori.values())  # valore piu' alto per questa metrica
    migliori = [nome for nome in valori if valori[nome] == massimo]  # chi ha il valore piu' alto
    print(  # stampo una riga della tabella
        f"{metrica:<10} {valori['LogReg']:>8.4f} {valori['SVM']:>8.4f} "  # valori di LogReg e SVM
        f"{valori['MLP']:>8.4f}  {', '.join(migliori)}"  # valore della MLP e modello migliore
    )


# -----------------------------------------------------------------------------
# 13. SALVATAGGIO DEI RISULTATI IN JSON
# -----------------------------------------------------------------------------

# Salvo parametri e metriche in un file, cosi' i risultati restano disponibili
# anche dopo la chiusura del programma.

os.makedirs(CARTELLA_RISULTATI, exist_ok=True)  # creo la cartella se non esiste gia'
percorso = os.path.join(CARTELLA_RISULTATI, "risultati.json")  # percorso completo del file

contenuto = {  # tutto quello che voglio salvare
    "parametri": {  # parametri usati in questa esecuzione
        "seed": SEED,  # seed per la riproducibilita'
        "test_size": TEST_SIZE,  # quota di test
        "val_size": VAL_SIZE,  # quota di validation
        "mlp_hidden": HIDDEN,  # neuroni nascosti della MLP
        "mlp_dropout": DROPOUT,  # dropout della MLP
        "mlp_lr": LR,  # learning rate della MLP
        "mlp_batch_size": BATCH_SIZE,  # dimensione dei mini-batch
        "mlp_epochs": EPOCHS,  # numero massimo di epoche
        "mlp_epoca_migliore": miglior_epoca,  # epoca scelta dall'early stopping
    },
    "metriche": risultati,  # metriche dei tre modelli sul test
}

with open(percorso, "w", encoding="utf-8") as file:  # apro il file in scrittura
    json.dump(contenuto, file, indent=2)  # scrivo il dizionario in formato JSON leggibile

print("\nRisultati salvati in:", percorso)  # indico dove si trova il file
print("Nota: classe positiva = 1 (benigno).")  # convenzione usata per precision, recall e F1
