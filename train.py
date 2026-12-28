"""
Smart Onboarding Pipeline — Entrenamiento
Módulo 1: Clasificador de documentos (MobileNetV2 + Transfer Learning)
Módulo 2: Modelo de riesgo crediticio (LightGBM)

Las métricas finales se guardan en models/metrics.json.
"""

import copy
import json
import os
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from generate_data import CLASES, CSV_PATH, IMG_DIR, IMG_TEST_DIR, perfil_sin_ruido

RANDOM_SEED = 42
MODELS_DIR = "models"
EPOCHS = 10
FEATURES = [
    "edad", "ingreso_mensual", "antiguedad_empleo_años",
    "num_creditos_activos", "dias_mora_historico",
    "tipo_documento", "monto_solicitado", "tiene_buró_negativo",
]

_normalizar = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

# Sin volteo horizontal: un documento en espejo no existe en la práctica
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomAffine(degrees=12, translate=(0.08, 0.08), scale=(0.85, 1.1), fill=240),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.5, hue=0.5),
    transforms.RandomGrayscale(p=0.2),
    transforms.ToTensor(),
    _normalizar,
])
transform_eval = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    _normalizar,
])


# ── Dataset personalizado ──────────────────────────────────────────────────────
class DocumentDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        return self.transform(Image.open(path).convert("RGB")), label


def listar_imagenes(img_dir):
    return [
        (os.path.join(img_dir, clase, fname), idx)
        for idx, clase in enumerate(CLASES)
        for fname in sorted(os.listdir(os.path.join(img_dir, clase)))
        if fname.endswith(".png")
    ]


def crear_datasets():
    """Separa train y validación; solo train lleva augmentation."""
    samples = listar_imagenes(IMG_DIR)
    train, val = train_test_split(
        samples, test_size=0.2, random_state=RANDOM_SEED,
        stratify=[label for _, label in samples],
    )
    return DocumentDataset(train, transform_train), DocumentDataset(val, transform_eval)


# ── Módulo 1: Clasificador de documentos ──────────────────────────────────────
def evaluar_clasificador(model, loader, criterion, device):
    """Devuelve (loss, accuracy)."""
    model.eval()
    loss = correct = total = 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss += criterion(outputs, labels).item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)
    return loss / total, correct / total


def entrenar_clasificador_documentos():
    print("\n" + "=" * 50)
    print("MÓDULO 1: Clasificador de Documentos (MobileNetV2)")
    print("=" * 50)
    torch.manual_seed(RANDOM_SEED)

    train_ds, val_ds = crear_datasets()
    test_ds = DocumentDataset(listar_imagenes(IMG_TEST_DIR), transform_eval)
    workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                              num_workers=workers, persistent_workers=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    test_loader = DataLoader(test_ds, batch_size=32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)

    # Congelar capas base — solo entrenamos el clasificador final
    for param in model.features.parameters():
        param.requires_grad = False
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(model.last_channel, len(CLASES)),
    )
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=0.003)

    mejor_loss, mejor_estado = float("inf"), None
    for epoch in range(EPOCHS):
        model.train()
        model.features.eval()  # la base congelada no debe actualizar su BatchNorm
        running_loss = correct = total = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(labels)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += len(labels)

        val_loss, val_acc = evaluar_clasificador(model, val_loader, criterion, device)
        print(f"Época {epoch+1:02d}/{EPOCHS} | "
              f"Train Loss: {running_loss/total:.3f} Acc: {100*correct/total:.1f}% | "
              f"Val Loss: {val_loss:.3f} Acc: {100*val_acc:.1f}%")
        if val_loss < mejor_loss:
            mejor_loss, mejor_estado = val_loss, copy.deepcopy(model.state_dict())

    # Nos quedamos con la mejor época según validación; el test solo se mira al final
    model.load_state_dict(mejor_estado)
    _, val_acc = evaluar_clasificador(model, val_loader, criterion, device)
    _, test_acc = evaluar_clasificador(model, test_loader, criterion, device)
    print(f"Validación: {100*val_acc:.1f}% | Test (disposición no vista): {100*test_acc:.1f}%")

    torch.save(model.state_dict(), os.path.join(MODELS_DIR, "doc_classifier.pth"))
    print(f"✅ Modelo guardado en {MODELS_DIR}/doc_classifier.pth")
    return {"val_accuracy": round(val_acc, 4), "test_accuracy": round(test_acc, 4)}


# ── Módulo 2: Modelo de riesgo crediticio ─────────────────────────────────────
def crear_modelo_riesgo(n_estimators):
    return lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=7,
        min_child_samples=100,
        reg_lambda=20,
        subsample=0.8,
        subsample_freq=1,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        verbose=-1,
    )


def entrenar_modelo_riesgo():
    print("\n" + "=" * 50)
    print("MÓDULO 2: Modelo de Riesgo Crediticio (LightGBM)")
    print("=" * 50)

    df = pd.read_csv(CSV_PATH)
    y = df["perfil_riesgo"]
    df_train, df_test, y_train, y_test = train_test_split(
        df, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )
    X_train, X_test = df_train[FEATURES], df_test[FEATURES]

    # Early stopping con una partición de train; el test no interviene
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_SEED, stratify=y_train
    )
    buscador = crear_modelo_riesgo(300)
    buscador.fit(X_fit, y_fit, eval_set=[(X_val, y_val)],
                 callbacks=[lgb.early_stopping(50, verbose=False)])
    n_arboles = buscador.best_iteration_

    cv = cross_val_score(
        crear_modelo_riesgo(n_arboles), X_train, y_train, scoring="f1_macro",
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED),
    )
    model = crear_modelo_riesgo(n_arboles).fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metricas = {
        "train_f1_macro": f1_score(y_train, model.predict(X_train), average="macro"),
        "cv_f1_macro": cv.mean(),
        "cv_f1_macro_std": cv.std(),
        "test_f1_macro": f1_score(y_test, y_pred, average="macro"),
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_recall_alto_riesgo": recall_score(y_test, y_pred, labels=[2], average=None)[0],
        "techo_f1_macro": f1_score(y_test, perfil_sin_ruido(df_test), average="macro"),
    }
    metricas = {k: round(float(v), 4) for k, v in metricas.items()}
    metricas["n_arboles"] = int(n_arboles)

    print("\nReporte de clasificación (test):")
    print(classification_report(
        y_test, y_pred,
        target_names=["Bajo Riesgo", "Riesgo Medio", "Alto Riesgo"]
    ))
    for k, v in metricas.items():
        print(f"   {k}: {v}")

    with open(os.path.join(MODELS_DIR, "risk_model.pkl"), "wb") as f:
        pickle.dump(model, f)
    print(f"✅ Modelo guardado en {MODELS_DIR}/risk_model.pkl")
    return metricas


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("Smart Onboarding Pipeline — Entrenamiento")
    print("=" * 50)
    os.makedirs(MODELS_DIR, exist_ok=True)
    np.random.seed(RANDOM_SEED)
    metricas = {
        "documentos": entrenar_clasificador_documentos(),
        "riesgo": entrenar_modelo_riesgo(),
    }
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=2)
    print("\n✅ Ambos modelos entrenados. Siguiente paso: api/main.py")
