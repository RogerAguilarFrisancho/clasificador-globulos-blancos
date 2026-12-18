"""Interfaz para probar y comparar los modelos de glóbulos blancos.
Ejecutar:  .venv\\Scripts\\python -m streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import datasets, models, transforms

RAIZ = Path(__file__).parent
TEST_DIR = RAIZ / "dataset2-master" / "dataset2-master" / "images" / "TEST"
CLASES = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]
ES = ["Eosinófilo", "Linfocito", "Monocito", "Neutrófilo"]
RUTAS = {
    "v3 (más aumentos)": RAIZ / "outputs_aug" / "model.pt",
    "v2 (intermedio)": RAIZ / "outputs" / "model.pt",
    "base (train.py)": RAIZ / "mejor_modelo.pt",
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def cargar(ruta):
    ck = torch.load(ruta, map_location=DEVICE)
    net = models.resnet18()
    if "model_state_dict" in ck:  # modelos de los cuadernos
        net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, 4))
        pesos, tam = ck["model_state_dict"], tuple(ck["img_size"])
    else:  # modelo de train.py
        net.fc = nn.Linear(net.fc.in_features, 4)
        pesos, tam = ck, (224, 224)
    net.load_state_dict(pesos)
    tf = transforms.Compose([
        transforms.Resize(tam),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return net.to(DEVICE).eval(), tf


@torch.no_grad()
def probabilidades(net, lote):
    """Promedia la imagen original y sus dos volteos."""
    lote = lote.to(DEVICE)
    vistas = [lote, lote.flip(3), lote.flip(2)]
    logits = sum(net(v) for v in vistas) / 3
    return logits.softmax(1).cpu()


st.set_page_config(page_title="Glóbulos blancos", page_icon="🔬", layout="wide")
st.title("🔬 Clasificador de glóbulos blancos")
st.caption("Proyecto académico. No sirve para diagnóstico médico.")

disponibles = [n for n, r in RUTAS.items() if r.exists()]
if not disponibles:
    st.error("No encontré modelos. Copia app.py en la carpeta 'proyecto IA'.")
    st.stop()
elegidos = st.sidebar.multiselect("Modelos a comparar", disponibles, default=disponibles[:2])
st.sidebar.write(f"Usando: {DEVICE.upper()}")
if not elegidos:
    st.info("Elige al menos un modelo en la barra lateral.")
    st.stop()

tab_img, tab_test = st.tabs(["Probar imágenes", "Evaluar carpeta TEST"])

with tab_img:
    archivos = st.file_uploader("Sube una o varias imágenes",
                                type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    resumen = []
    for i, archivo in enumerate(archivos or []):
        img = Image.open(archivo).convert("RGB")
        filas = []
        for nombre in elegidos:
            net, tf = cargar(RUTAS[nombre])
            p = probabilidades(net, tf(img).unsqueeze(0))[0]
            filas += [{"Modelo": nombre, "Clase": c, "Probabilidad (%)": 100 * v.item()}
                      for c, v in zip(ES, p)]
            resumen.append({"Imagen": archivo.name, "Modelo": nombre,
                            "Predicción": ES[p.argmax()],
                            "Confianza (%)": round(100 * p.max().item(), 1)})
        izq, der = st.columns([1, 2])
        izq.image(img, caption=archivo.name)
        for r in resumen[-len(elegidos):]:
            izq.write(f"**{r['Modelo']}**: {r['Predicción']} ({r['Confianza (%)']} %)")
        fig = px.bar(pd.DataFrame(filas), x="Clase", y="Probabilidad (%)",
                     color="Modelo", barmode="group", range_y=[0, 100])
        der.plotly_chart(fig, key=f"img{i}")
        st.divider()
    if resumen:
        df = pd.DataFrame(resumen)
        st.subheader("Resumen")
        conteo = df.groupby(["Predicción", "Modelo"]).size().reset_index(name="Imágenes")
        st.plotly_chart(px.bar(conteo, x="Predicción", y="Imágenes",
                               color="Modelo", barmode="group"), key="conteo")
        st.dataframe(df, hide_index=True)
        st.download_button("Descargar resultados (CSV)",
                           df.to_csv(index=False).encode("utf-8-sig"), "predicciones.csv")

with tab_test:
    st.write("Evalúa los modelos elegidos con las imágenes de TEST.")
    if not TEST_DIR.exists():
        st.warning(f"No existe la carpeta {TEST_DIR}")
    elif st.button("Evaluar"):
        globales = []
        for nombre in elegidos:
            net, tf = cargar(RUTAS[nombre])
            datos = torch.utils.data.DataLoader(datasets.ImageFolder(TEST_DIR, tf), 32)
            matriz = torch.zeros(4, 4, dtype=torch.int64)
            barra = st.progress(0.0, text=nombre)
            for n, (x, y) in enumerate(datos, 1):
                for real, pred in zip(y, probabilidades(net, x).argmax(1)):
                    matriz[real, pred] += 1
                barra.progress(n / len(datos), text=nombre)
            acc = 100 * matriz.diag().sum().item() / matriz.sum().item()
            recall = 100 * matriz.diag() / matriz.sum(1)
            globales += [{"Modelo": nombre, "Clase": c, "Recall (%)": v.item()}
                         for c, v in zip(ES, recall)]
            st.subheader(f"{nombre}: {acc:.2f} % de exactitud")
            st.plotly_chart(px.imshow(matriz.numpy(), x=ES, y=ES, text_auto=True,
                                      color_continuous_scale="Blues",
                                      labels={"x": "Predicción", "y": "Real"}), key=f"cm{nombre}")
        st.plotly_chart(px.bar(pd.DataFrame(globales), x="Clase", y="Recall (%)",
                               color="Modelo", barmode="group"), key="recall")
