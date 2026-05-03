import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
from PIL import Image, ImageTk
import tensorflow as tf
import customtkinter as ctk
from tkinter import filedialog
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIGURACIÓN
# ─────────────────────────────────────────────
IMG_SIZE    = 64
CLASES      = ['D', 'P', 'R', 'X', 'H']
RUTA_MODELO = r'C:\Users\walmart\Downloads\Red neuronal\modelo_DPRHX.keras'

COLOR_ACTIVO   = "#22D3EE"   # cyan — consonantes grupo 2
COLOR_INACTIVO = "#3A3A5C"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ─────────────────────────────────────────────
# CARGAR MODELO
# ─────────────────────────────────────────────
print("Cargando modelo (D P R X H)...")
modelo = tf.keras.models.load_model(RUTA_MODELO)
print(f"Modelo listo! — clases: {', '.join(CLASES)}")

# ─────────────────────────────────────────────
# PREPROCESAR
# ─────────────────────────────────────────────
def preprocesar(ruta: str) -> np.ndarray:
    img = Image.open(ruta).convert('L')
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr[np.newaxis, ..., np.newaxis]

# ─────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Clasificador — Grupo 2: D P R X H")
        self.geometry("520x680")
        self.resizable(False, False)
        self.ruta_imagen = None
        self._construir_ui()

    def _construir_ui(self):

        # ── Título ────────────────────────────
        ctk.CTkLabel(
            self,
            text="🔤 Clasificador de Letras",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).pack(pady=(25, 2))

        ctk.CTkLabel(
            self,
            text="Grupo 2 — Consonantes: D  P  R  X  H",
            font=ctk.CTkFont(size=12),
            text_color="gray",
        ).pack(pady=(0, 12))

        # ── Zona imagen ───────────────────────
        self.frame_img = ctk.CTkFrame(self, width=260, height=260,
                                      corner_radius=16)
        self.frame_img.pack(pady=4)
        self.frame_img.pack_propagate(False)

        self.lbl_img = ctk.CTkLabel(
            self.frame_img,
            text="📁\n\nNinguna imagen\nseleccionada",
            font=ctk.CTkFont(size=13),
            text_color="gray",
        )
        self.lbl_img.place(relx=0.5, rely=0.5, anchor="center")

        # ── Botón seleccionar ─────────────────
        ctk.CTkButton(
            self,
            text="Seleccionar imagen",
            font=ctk.CTkFont(size=14, weight="bold"),
            height=42,
            corner_radius=12,
            command=self._seleccionar_imagen,
        ).pack(pady=10, padx=40, fill="x")

        # ── Resultado: letra grande ───────────
        self.lbl_resultado = ctk.CTkLabel(
            self,
            text="—",
            font=ctk.CTkFont(size=72, weight="bold"),
            text_color=COLOR_ACTIVO,
        )
        self.lbl_resultado.pack(pady=(4, 0))

        self.lbl_confianza = ctk.CTkLabel(
            self,
            text="",
            font=ctk.CTkFont(size=13),
            text_color="gray",
        )
        self.lbl_confianza.pack(pady=(0, 8))

        # ── Panel de barras ───────────────────
        self.frame_barras = ctk.CTkFrame(self, corner_radius=12)
        self.frame_barras.pack(padx=28, pady=4, fill="x")

        ctk.CTkLabel(
            self.frame_barras,
            text="Probabilidades por clase",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="gray",
        ).pack(pady=(10, 6))

        self.barras      = {}
        self.labels_prob = {}

        for letra in CLASES:
            fila = ctk.CTkFrame(self.frame_barras, fg_color="transparent")
            fila.pack(fill="x", padx=15, pady=3)

            ctk.CTkLabel(
                fila, text=letra,
                font=ctk.CTkFont(size=13, weight="bold"),
                width=24,
            ).pack(side="left")

            barra = ctk.CTkProgressBar(fila, height=16, corner_radius=6,
                                       progress_color=COLOR_INACTIVO)
            barra.set(0)
            barra.pack(side="left", fill="x", expand=True, padx=8)
            self.barras[letra] = barra

            lbl_p = ctk.CTkLabel(
                fila, text="0%",
                font=ctk.CTkFont(size=11),
                width=38,
            )
            lbl_p.pack(side="left")
            self.labels_prob[letra] = lbl_p

        ctk.CTkFrame(self.frame_barras, height=8,
                     fg_color="transparent").pack()

    # ──────────────────────────────────────────
    def _seleccionar_imagen(self):
        ruta = filedialog.askopenfilename(
            title="Seleccionar imagen",
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp *.gif *.tiff")],
        )
        if not ruta:
            return
        self.ruta_imagen = ruta
        self._mostrar_imagen(ruta)
        self._clasificar(ruta)

    def _mostrar_imagen(self, ruta: str):
        img  = Image.open(ruta).convert("RGB")
        img  = img.resize((240, 240), Image.LANCZOS)
        foto = ImageTk.PhotoImage(img)
        self.lbl_img.configure(image=foto, text="")
        self.lbl_img.image = foto

    def _clasificar(self, ruta: str):
        tensor = preprocesar(ruta)
        probs  = modelo.predict(tensor, verbose=0)[0]
        idx    = int(np.argmax(probs))
        letra  = CLASES[idx]
        conf   = float(probs[idx])

        self.lbl_resultado.configure(text=letra, text_color=COLOR_ACTIVO)
        self.lbl_confianza.configure(text=f"Confianza: {conf:.1%}")

        for i, c in enumerate(CLASES):
            p = float(probs[i])
            self.barras[c].set(p)
            self.labels_prob[c].configure(text=f"{p:.0%}")
            color = COLOR_ACTIVO if c == letra else COLOR_INACTIVO
            self.barras[c].configure(progress_color=color)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.mainloop()