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
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

import documentos
import riesgo
from generate_data import CLASES, IMG_DIR, IMG_TEST_DIR

RANDOM_SEED = 42
MODELS_DIR = "models"
EPOCHS = 10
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


def features_de(model, samples, device):
    loader = DataLoader(DocumentDataset(samples, transform_eval), batch_size=32)
    model.eval()
    with torch.no_grad():
        return torch.cat([
            documentos.extraer_features(model, imgs.to(device)).cpu() for imgs, _ in loader
        ])


def guardar_referencia(model, train_samples, val_samples, test_samples, device):
    """Guarda con qué comparar para descartar imágenes que no son documentos."""
    referencia = documentos.crear_referencia(
        features_de(model, train_samples, device), features_de(model, val_samples, device)
    )
    torch.save(referencia, os.path.join(MODELS_DIR, "doc_reference.pth"))
    admitidos = documentos.es_documento(features_de(model, test_samples, device), referencia)
    tasa = admitidos.float().mean().item()
    print(f"Documentos de test admitidos: {100*tasa:.1f}%")
    return tasa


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
    admitidos = guardar_referencia(
        model, train_ds.samples, val_ds.samples, test_ds.samples, device
    )
    return {
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_documentos_admitidos": round(admitidos, 4),
    }


# ── Módulo 2: Modelo de riesgo crediticio ─────────────────────────────────────
def crear_modelo_riesgo(n_estimators):
    # Sin class_weight: distorsionaría la probabilidad de impago
    return lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=7,
        min_child_samples=100,
        reg_lambda=20,
        subsample=0.8,
        subsample_freq=1,
        random_state=RANDOM_SEED,
        verbose=-1,
    )


def entrenar_modelo_riesgo():
    print("\n" + "=" * 50)
    print("MÓDULO 2: Modelo de Riesgo Crediticio (LightGBM)")
    print("=" * 50)

    train, test = riesgo.separar(riesgo.cargar_datos())
    X_train, y_train = riesgo.construir_features(train), train["impago"]
    X_test, y_test = riesgo.construir_features(test), test["impago"].to_numpy()

    # Early stopping con una partición de train; el test no interviene
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_SEED, stratify=y_train
    )
    buscador = crear_modelo_riesgo(500)
    buscador.fit(X_fit, y_fit, eval_set=[(X_val, y_val)],
                 callbacks=[lgb.early_stopping(50, verbose=False)])
    n_arboles = buscador.best_iteration_

    cv = cross_val_score(
        crear_modelo_riesgo(n_arboles), X_train, y_train, scoring="roc_auc",
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED),
    )
    model = crear_modelo_riesgo(n_arboles).fit(X_train, y_train)

    prob = model.predict_proba(X_test)[:, 1]
    metricas = {
        "train_auc": roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]),
        "cv_auc": cv.mean(),
        "cv_auc_std": cv.std(),
        "test_auc": roc_auc_score(y_test, prob),
        "test_pr_auc": average_precision_score(y_test, prob),
        "test_brier": brier_score_loss(y_test, prob),
        "test_tasa_impago": y_test.mean(),
    }
    metricas = {k: round(float(v), 4) for k, v in metricas.items()}
    metricas["n_arboles"] = int(n_arboles)

    niveles = np.array([riesgo.perfil(p) for p in prob])
    metricas["niveles_test"] = {
        nivel: {
            "clientes": round(float((niveles == nivel).mean()), 4),
            "impago": round(float(y_test[niveles == nivel].mean()), 4),
        }
        for nivel in riesgo.PERFILES
    }
    print(json.dumps(metricas, indent=2, ensure_ascii=False))

    # El rango entrenado viaja con el modelo: la API no aprueba fuera de él
    rango = {
        campo: tuple(float(v) for v in train[campo].quantile([0.001, 0.999]))
        for campo in riesgo.NUMERICAS
    }
    with open(os.path.join(MODELS_DIR, "risk_model.pkl"), "wb") as f:
        pickle.dump({"modelo": model, "rango": rango}, f)
    print(f"Rango evaluable: {rango}")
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
        json.dump(metricas, f, indent=2, ensure_ascii=False)
    print("\n✅ Ambos modelos entrenados. Siguiente paso: api/main.py")
