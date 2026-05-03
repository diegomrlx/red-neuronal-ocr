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
# CONFIGURACIÓN  ← solo editar aquí para escalar
# ─────────────────────────────────────────────
IMG_SIZE    = 64
CLASES      = ['A', 'E', 'I', 'O', 'U', 'L', 'S', 'T', 'M', 'C']  # 10 clases
VOCALES     = {'A', 'E', 'I', 'O', 'U'}                             # para colorear
RUTA_MODELO = r'C:\Users\walmart\Downloads\Red neuronal\modelo_10letras.keras'

# Colores por tipo de letra
COLOR_VOCAL     = "#A855F7"   # púrpura  → vocales
COLOR_CONSONANT = "#22D3EE"   # cyan     → consonantes
COLOR_INACTIVE  = "#3A3A5C"   # gris oscuro

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ─────────────────────────────────────────────
# CARGAR MODELO
# ─────────────────────────────────────────────
print("Cargando modelo (10 clases)...")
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
        self.title("Clasificador de Letras — 10 clases")
        # Ventana más alta para acomodar 10 barras
        self.geometry("540x820")
        self.resizable(False, False)
        self.ruta_imagen = None
        self._construir_ui()

    # ──────────────────────────────────────────
    def _construir_ui(self):

        # ── Título ────────────────────────────
        ctk.CTkLabel(
            self,
            text="🔤 Clasificador de Letras",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).pack(pady=(25, 2))

        ctk.CTkLabel(
            self,
            text="Vocales (A E I O U)  ·  Consonantes (L S T M C)",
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
            text_color=COLOR_VOCAL,
        )
        self.lbl_resultado.pack(pady=(4, 0))

        # Tipo de letra (vocal / consonante) + confianza en la misma fila
        fila_info = ctk.CTkFrame(self, fg_color="transparent")
        fila_info.pack(pady=(0, 6))

        self.lbl_tipo = ctk.CTkLabel(
            fila_info,
            text="",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="gray",
        )
        self.lbl_tipo.pack(side="left", padx=6)

        self.lbl_confianza = ctk.CTkLabel(
            fila_info,
            text="",
            font=ctk.CTkFont(size=12),
            text_color="gray",
        )
        self.lbl_confianza.pack(side="left", padx=6)

        # ── Panel de barras ───────────────────
        self.frame_barras = ctk.CTkFrame(self, corner_radius=12)
        self.frame_barras.pack(padx=28, pady=4, fill="x")

        ctk.CTkLabel(
            self.frame_barras,
            text="Probabilidades por clase",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="gray",
        ).pack(pady=(8, 4))

        # Separador visual vocales / consonantes dinámico
        self.barras      = {}
        self.labels_prob = {}

        for i, letra in enumerate(CLASES):           # itera dinámicamente
            # Línea divisoria entre vocales y consonantes
            if i == len(VOCALES):
                sep = ctk.CTkFrame(self.frame_barras, height=1,
                                   fg_color="#444466")
                sep.pack(fill="x", padx=12, pady=(2, 4))
                ctk.CTkLabel(
                    self.frame_barras,
                    text="Consonantes",
                    font=ctk.CTkFont(size=10),
                    text_color="#555577",
                ).pack(anchor="w", padx=15)

            if i == 0:
                ctk.CTkLabel(
                    self.frame_barras,
                    text="Vocales",
                    font=ctk.CTkFont(size=10),
                    text_color="#555577",
                ).pack(anchor="w", padx=15)

            fila = ctk.CTkFrame(self.frame_barras, fg_color="transparent")
            fila.pack(fill="x", padx=12, pady=2)

            ctk.CTkLabel(
                fila, text=letra,
                font=ctk.CTkFont(size=13, weight="bold"),
                width=24,
            ).pack(side="left")

            barra = ctk.CTkProgressBar(fila, height=16, corner_radius=6,
                                       progress_color=COLOR_INACTIVE)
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

        # Padding inferior
        ctk.CTkFrame(self.frame_barras, height=6,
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
        self.lbl_img.image = foto          # evita que el GC elimine la referencia

    def _clasificar(self, ruta: str):
        tensor = preprocesar(ruta)
        probs  = modelo.predict(tensor, verbose=0)[0]   # shape: (NUM_CLASSES,)
        idx    = int(np.argmax(probs))
        letra  = CLASES[idx]
        conf   = float(probs[idx])

        # Color dinámico según tipo de letra (no hardcodeado)
        es_vocal = letra in VOCALES
        color    = COLOR_VOCAL if es_vocal else COLOR_CONSONANT
        tipo_txt = "Vocal" if es_vocal else "Consonante"

        # Actualizar widgets de resultado
        self.lbl_resultado.configure(text=letra, text_color=color)
        self.lbl_tipo.configure(
            text=f"[{tipo_txt}]",
            text_color=color,
        )
        self.lbl_confianza.configure(
            text=f"Confianza: {conf:.1%}"
        )

        # Actualizar barras — dinámico sobre CLASES
        for i, c in enumerate(CLASES):
            p = float(probs[i])
            self.barras[c].set(p)
            self.labels_prob[c].configure(text=f"{p:.0%}")
            if c == letra:
                self.barras[c].configure(progress_color=color)
            else:
                self.barras[c].configure(progress_color=COLOR_INACTIVE)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.mainloop()