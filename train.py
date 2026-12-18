"""Clasifica 4 tipos de glóbulos blancos con transfer learning (ResNet18)."""
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms

BASE = Path(__file__).parent / "dataset2-master" / "dataset2-master" / "images"
EPOCAS = 8
LOTE = 32  # si te quedas sin memoria, baja a 16


def evaluar(modelo, loader, device):
    modelo.eval()
    matriz = torch.zeros(4, 4, dtype=torch.int64)
    with torch.no_grad():
        for x, y in loader:
            pred = modelo(x.to(device)).argmax(1).cpu()
            for real, p in zip(y, pred):
                matriz[real, p] += 1
    return matriz.diag().sum().item() / matriz.sum().item(), matriz


def main():
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Usando:", device)

    normalizar = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tf_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        normalizar,
    ])
    tf_eval = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        normalizar,
    ])

    completo = datasets.ImageFolder(BASE / "TRAIN", tf_train)
    n_val = int(0.15 * len(completo))
    train, val = random_split(completo, [len(completo) - n_val, n_val])
    # la validación usa las mismas imágenes elegidas, pero sin aumentos
    val.dataset = datasets.ImageFolder(BASE / "TRAIN", tf_eval)
    test = datasets.ImageFolder(BASE / "TEST", tf_eval)

    train_dl = DataLoader(train, LOTE, shuffle=True, num_workers=2)
    val_dl = DataLoader(val, LOTE, num_workers=2)
    test_dl = DataLoader(test, LOTE, num_workers=2)

    modelo = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    modelo.fc = nn.Linear(modelo.fc.in_features, 4)
    modelo.to(device)

    criterio = nn.CrossEntropyLoss()
    optimizador = torch.optim.Adam(modelo.parameters(), lr=1e-4)
    mejor = 0.0

    for epoca in range(1, EPOCAS + 1):
        modelo.train()
        total = 0.0
        for i, (x, y) in enumerate(train_dl, 1):
            x, y = x.to(device), y.to(device)
            optimizador.zero_grad()
            perdida = criterio(modelo(x), y)
            perdida.backward()
            optimizador.step()
            total += perdida.item()
            if i % 20 == 0:
                print(f"  época {epoca}: lote {i}/{len(train_dl)}")

        acc_val, _ = evaluar(modelo, val_dl, device)
        print(f"Época {epoca}: pérdida {total / len(train_dl):.4f} | validación {acc_val:.2%}")
        if acc_val > mejor:
            mejor = acc_val
            torch.save(modelo.state_dict(), "mejor_modelo.pt")

    modelo.load_state_dict(torch.load("mejor_modelo.pt", map_location=device))
    acc_test, matriz = evaluar(modelo, test_dl, device)
    print(f"\nPrecisión en TEST: {acc_test:.2%}")
    print("Clases:", test.classes)
    print("Matriz de confusión (filas = real, columnas = predicción):")
    print(matriz.numpy())


if __name__ == "__main__":
    main()
