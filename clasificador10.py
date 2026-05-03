"""
=============================================================
  CLASIFICADOR DE LETRAS CON RED NEURONAL CONVOLUCIONAL
=============================================================
  Arquitectura : CNN (Convolutional Neural Network)
  Clases       : A, E, I, O, U, L, S, T, M, C  (10 clases)
  Input        : Imagen 64x64 en escala de grises
  Extensión de : clasificador_vocales.py (5 vocales → 10 letras)
=============================================================
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import confusion_matrix
import itertools

# ─────────────────────────────────────────────
# CONFIGURACIÓN GLOBAL  ← únicas variables a editar para escalar
# ─────────────────────────────────────────────
IMG_SIZE          = 64
NUM_CLASSES       = 10                                      # ← era 5
CLASES            = ['A', 'E', 'I', 'O', 'U',              # ← vocales originales
                     'L', 'S', 'T', 'M', 'C']              # ← consonantes nuevas
EPOCHS            = 50
BATCH_SIZE        = 32
SAMPLES_PER_CLASS = 400

# Ruta del modelo pre-entrenado (sólo para Opción B)
RUTA_MODELO_BASE  = r'C:\Users\walmart\Downloads\Red neuronal\modelo_vocales.keras'
RUTA_SALIDA       = r'C:\Users\walmart\Downloads\Red neuronal\clasificador_10letras.png'
RUTA_MODELO_NUEVO = r'C:\Users\walmart\Downloads\Red neuronal\modelo_10letras.keras'


# ══════════════════════════════════════════════════════════════
# 1. GENERADOR DE DATOS SINTÉTICOS
#    — sin hardcodeo: itera sobre CLASES dinámicamente —
# ══════════════════════════════════════════════════════════════

FUENTES = [
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/times.ttf",
    "C:/Windows/Fonts/timesbd.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "C:/Windows/Fonts/verdana.ttf",
    "C:/Windows/Fonts/georgia.ttf",
    "C:/Windows/Fonts/comic.ttf",
    "C:/Windows/Fonts/trebuc.ttf",
]


def cargar_fuente(size: int):
    for ruta in FUENTES:
        try:
            return ImageFont.truetype(ruta, size)
        except Exception:
            pass
    return ImageFont.load_default()


def generar_imagen_letra(letra: str, size: int = IMG_SIZE) -> np.ndarray:
    """Genera imagen sintética con variaciones realistas.
    Funciona con cualquier carácter de CLASES sin modificación."""
    img  = Image.new('L', (size, size), color=255)
    draw = ImageDraw.Draw(img)

    font_size = np.random.randint(32, 54)
    font      = cargar_fuente(font_size)
    x_off     = np.random.randint(-5, 6)
    y_off     = np.random.randint(-5, 6)
    color     = np.random.randint(0, 50)

    bbox = draw.textbbox((0, 0), letra, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (size - tw) // 2 + x_off
    y = (size - th) // 2 + y_off
    draw.text((x, y), letra, fill=color, font=font)

    angle = np.random.uniform(-10, 10)
    img   = img.rotate(angle, fillcolor=255, resample=Image.BILINEAR)

    if np.random.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(
            radius=np.random.uniform(0.3, 1.0)))

    arr   = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, np.random.uniform(2, 10), arr.shape)
    arr   = np.clip(arr + noise, 0, 255)
    factor = np.random.uniform(0.75, 1.05)
    arr   = np.clip(arr * factor, 0, 255)
    return arr.astype(np.uint8)


def generar_dataset(samples_per_class: int = SAMPLES_PER_CLASS):
    """Genera dataset para todas las clases en CLASES (dinámico)."""
    total = samples_per_class * NUM_CLASSES
    print(f"  Generando {total} imágenes ({NUM_CLASSES} clases × {samples_per_class})...")
    X, y = [], []
    for idx, letra in enumerate(CLASES):          # itera CLASES dinámicamente
        for _ in range(samples_per_class):
            img = generar_imagen_letra(letra)
            X.append(img)
            y.append(idx)
    X = np.array(X, dtype=np.float32) / 255.0
    X = X[..., np.newaxis]
    y = np.array(y, dtype=np.int32)
    perm = np.random.permutation(len(X))
    return X[perm], y[perm]


# ══════════════════════════════════════════════════════════════
# 2. ARQUITECTURA CNN
#    — idéntica a la original; sólo la última capa usa NUM_CLASSES —
# ══════════════════════════════════════════════════════════════

def construir_modelo() -> tf.keras.Model:
    """
    CNN de tres bloques convolucionales + clasificador FC.

    Arquitectura (sin cambios respecto al original):
      INPUT (64,64,1)
        Bloque1: Conv32 → BN → ReLU → Conv32 → BN → ReLU → MaxPool → Drop(0.25)
        Bloque2: Conv64 → BN → ReLU → Conv64 → BN → ReLU → MaxPool → Drop(0.25)
        Bloque3: Conv128 → BN → ReLU → GlobalAvgPool → Drop(0.4)
        FC:      Dense(256) → BN → ReLU → Drop(0.5)
                 Dense(128) → ReLU → Drop(0.3)
        OUTPUT:  Dense(NUM_CLASSES, softmax)  ← única diferencia: 10 en vez de 5

    Nota — Softmax sobre NUM_CLASSES=10:
        La función softmax normaliza el vector de logits para que la suma
        de las 10 probabilidades sea exactamente 1.0.  Cuantas más clases
        se agreguen en CLASES, más "compite" cada clase por ese total,
        por lo que modelos bien calibrados tendrán confianzas menores en
        escenarios de alta ambigüedad entre clases similares (ej. 'S' vs 'C').
    """
    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="imagen_entrada")

    # ── Bloque 1 ──────────────────────────────────────────────
    x = layers.Conv2D(32, (3, 3), padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(32, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # ── Bloque 2 ──────────────────────────────────────────────
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # ── Bloque 3 ──────────────────────────────────────────────
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)

    # ── Clasificador FC ───────────────────────────────────────
    x   = layers.Dense(256)(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Activation('relu')(x)
    x   = layers.Dropout(0.5)(x)
    x   = layers.Dense(128, activation='relu')(x)
    x   = layers.Dropout(0.3)(x)
    # Softmax distribuye probabilidad sobre NUM_CLASSES clases (10 ahora)
    out = layers.Dense(NUM_CLASSES, activation='softmax',
                       name="prediccion")(x)

    modelo = models.Model(inputs=inp, outputs=out, name="CNN_10Letras")
    modelo.compile(
        optimizer=optimizers.Adam(learning_rate=5e-4),
        # sparse_categorical_crossentropy: acepta etiquetas enteras (0-9)
        # y es compatible con cualquier NUM_CLASSES sin cambios adicionales.
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return modelo


# ══════════════════════════════════════════════════════════════
# 3. DATA AUGMENTATION EN TIEMPO REAL
# ══════════════════════════════════════════════════════════════

def augment(x, y):
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_brightness(x, max_delta=0.1)
    x = tf.image.random_contrast(x, 0.85, 1.15)
    x = tf.clip_by_value(x, 0.0, 1.0)
    return x, y


# ══════════════════════════════════════════════════════════════
# 4A. ENTRENAMIENTO DESDE CERO  (Opción A)
# ══════════════════════════════════════════════════════════════

def entrenar_modelo(modelo, X_train, y_train, X_val, y_val):
    """Entrena el modelo completo desde cero con las 10 clases."""
    ds_train = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(len(X_train))
        .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    ds_val = (
        tf.data.Dataset.from_tensor_slices((X_val, y_val))
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=12,
                      restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=5, min_lr=1e-6, verbose=0),
    ]
    historia = modelo.fit(
        ds_train,
        validation_data=ds_val,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=0,
    )
    return historia


# ══════════════════════════════════════════════════════════════
# 4B. APRENDIZAJE INCREMENTAL  (Opción B)
#     Carga pesos de las 5 vocales y reentrena sólo capas FC
# ══════════════════════════════════════════════════════════════

def construir_modelo_incremental(ruta_base: str) -> tf.keras.Model:
    """
    Carga el modelo base de 5 clases, reemplaza la cabeza de clasificación
    por una nueva de NUM_CLASSES salidas y congela los bloques convolucionales.

    Estrategia de congelado:
      - Las capas convolucionales ya aprendieron características de bajo nivel
        (bordes, curvas) válidas para cualquier letra.
      - Sólo reentrenamos las capas densas (head) que aprenden la combinación
        específica de características para cada clase.
      - Esto reduce drásticamente el tiempo de entrenamiento y evita el
        olvido catastrófico de lo aprendido en las 5 vocales.
    """
    print(f"  Cargando modelo base desde: {ruta_base}")
    modelo_base = tf.keras.models.load_model(ruta_base)

    # Extrae la salida del penúltimo Dropout (antes de la capa 'prediccion')
    capa_anterior = modelo_base.get_layer(index=-2).output  # Dropout(0.3)

    # Nueva cabeza con NUM_CLASSES salidas
    nueva_salida = layers.Dense(NUM_CLASSES, activation='softmax',
                                name="prediccion_nueva")(capa_anterior)
    modelo_nuevo = models.Model(inputs=modelo_base.input,
                                outputs=nueva_salida,
                                name="CNN_10Letras_Incremental")

    # ── Congelar bloques convolucionales ──────────────────────
    # Se descongelan únicamente las últimas 3 capas (Dense head)
    for layer in modelo_nuevo.layers[:-3]:
        layer.trainable = False

    capas_entrenar = sum(1 for l in modelo_nuevo.layers if l.trainable)
    capas_total    = len(modelo_nuevo.layers)
    print(f"  Capas entrenables: {capas_entrenar}/{capas_total}  "
          f"(bloques convolucionales congelados)")

    modelo_nuevo.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),   # LR mayor al reentrenar solo FC
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return modelo_nuevo


def entrenar_incremental(modelo, X_train, y_train, X_val, y_val):
    """Reentrena únicamente las capas densas (head) del modelo incremental."""
    return entrenar_modelo(modelo, X_train, y_train, X_val, y_val)


# ══════════════════════════════════════════════════════════════
# 5. INTERFAZ DE PREDICCIÓN
#    — sin cambios estructurales; funciona para cualquier NUM_CLASSES —
# ══════════════════════════════════════════════════════════════

def preprocesar_imagen(entrada) -> np.ndarray:
    """
    Preprocesa una imagen para la red neuronal.

    Acepta:
      - str        : ruta a archivo de imagen
      - np.ndarray : array (H,W) o (H,W,C)
      - PIL.Image  : imagen PIL

    Devuelve tensor (1, 64, 64, 1) normalizado en [0,1].
    """
    if isinstance(entrada, str):
        img = Image.open(entrada).convert('L')
    elif isinstance(entrada, np.ndarray):
        img = Image.fromarray(entrada).convert('L')
    elif isinstance(entrada, Image.Image):
        img = entrada.convert('L')
    else:
        raise TypeError(f"Tipo no soportado: {type(entrada)}")

    img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr[np.newaxis, ..., np.newaxis]


def predecir(modelo, imagen) -> dict:
    """
    Clasifica una imagen de letra.

    Args:
        modelo : modelo Keras entrenado (compatible con cualquier NUM_CLASSES)
        imagen : ruta (str), np.ndarray o PIL.Image

    Returns:
        {
          'letra'          : 'A',
          'confianza'      : 0.921,
          'probabilidades' : {'A': 0.921, 'E': 0.012, ..., 'C': 0.003}
                             # ahora 10 entradas, dependiendo de CLASES
        }
    """
    tensor = preprocesar_imagen(imagen)
    probs  = modelo.predict(tensor, verbose=0)[0]
    idx    = int(np.argmax(probs))
    return {
        'letra'          : CLASES[idx],
        'confianza'      : float(probs[idx]),
        # dict dinámico: funciona para cualquier tamaño de CLASES
        'probabilidades' : {c: float(p) for c, p in zip(CLASES, probs)},
    }


# ══════════════════════════════════════════════════════════════
# 6. MATRIZ DE CONFUSIÓN  ← nueva funcionalidad obligatoria
# ══════════════════════════════════════════════════════════════

def matriz_confusion(modelo, X_val: np.ndarray, y_val: np.ndarray,
                     normalizar: bool = True) -> plt.Figure:
    """
    Calcula y visualiza la matriz de confusión del modelo.

    Args:
        modelo     : modelo Keras entrenado
        X_val      : imágenes de validación  (N, 64, 64, 1)
        y_val      : etiquetas verdaderas    (N,)  — enteros 0..NUM_CLASSES-1
        normalizar : si True, muestra porcentajes; si False, conteos absolutos

    Returns:
        fig : figura matplotlib lista para guardar o mostrar.
    """
    print("  Calculando predicciones para matriz de confusión...")
    y_pred_probs = modelo.predict(X_val, batch_size=BATCH_SIZE, verbose=0)
    y_pred       = np.argmax(y_pred_probs, axis=1)

    # sklearn calcula la matriz; las etiquetas vienen de CLASES (dinámico)
    cm = confusion_matrix(y_val, y_pred, labels=list(range(NUM_CLASSES)))

    if normalizar:
        # Normalización por fila: % de aciertos por clase real
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot  = np.where(row_sums > 0, cm.astype(float) / row_sums, 0.0)
        fmt      = '.0%'
        titulo   = 'Matriz de Confusión (normalizada)'
    else:
        cm_plot = cm
        fmt     = 'd'
        titulo  = 'Matriz de Confusión (conteos)'

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor('#F8F9FA')
    ax.set_facecolor('#F8F9FA')

    im = ax.imshow(cm_plot, interpolation='nearest',
                   cmap=plt.cm.Blues, vmin=0,
                   vmax=(1.0 if normalizar else cm_plot.max()))

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_marks = np.arange(NUM_CLASSES)
    ax.set_xticks(tick_marks);  ax.set_xticklabels(CLASES, fontsize=12)
    ax.set_yticks(tick_marks);  ax.set_yticklabels(CLASES, fontsize=12)

    # Anotaciones en cada celda
    thresh = cm_plot.max() / 2.0
    for i, j in itertools.product(range(NUM_CLASSES), range(NUM_CLASSES)):
        valor = cm_plot[i, j]
        texto = f'{valor:.0%}' if normalizar else str(int(valor))
        ax.text(j, i, texto,
                ha='center', va='center', fontsize=9,
                color='white' if valor > thresh else '#2C3E50',
                fontweight='bold')

    ax.set_ylabel('Clase real',      fontsize=13, fontweight='bold')
    ax.set_xlabel('Clase predicha',  fontsize=13, fontweight='bold')
    ax.set_title(titulo,             fontsize=14, fontweight='bold', pad=15)

    # Línea divisoria vocales / consonantes
    ax.axhline(4.5, color='tomato',    linewidth=2, linestyle='--', alpha=0.7)
    ax.axvline(4.5, color='tomato',    linewidth=2, linestyle='--', alpha=0.7)
    ax.text(2, -0.8, 'Vocales',    ha='center', fontsize=9,
            color='tomato', fontweight='bold')
    ax.text(7, -0.8, 'Consonantes', ha='center', fontsize=9,
            color='tomato', fontweight='bold')

    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════
# 7. VISUALIZACIÓN COMPLETA
#    — adaptada a NUM_CLASSES dinámico (10 en vez de 5) —
# ══════════════════════════════════════════════════════════════

def graficar_todo(historia, modelo) -> plt.Figure:
    """
    Genera el panel de visualización completo.
    Layout adaptado a 10 clases sin errores de solapamiento.
    """
    fig = plt.figure(figsize=(24, 16))
    fig.patch.set_facecolor('#F8F9FA')

    val_acc = max(historia.history['val_accuracy'])
    fig.suptitle(
        f'Clasificador de Letras (10 clases) — CNN  |  Val Accuracy: {val_acc*100:.1f}%',
        fontsize=17, fontweight='bold', y=0.99
    )

    # ── Curva Accuracy ────────────────────────────────────────
    ax1 = fig.add_axes([0.04, 0.67, 0.24, 0.26])
    ep  = range(1, len(historia.history['accuracy']) + 1)
    ax1.plot(ep, historia.history['accuracy'],
             color='royalblue', lw=2, label='Train')
    ax1.plot(ep, historia.history['val_accuracy'],
             color='tomato', lw=2, label='Val', linestyle='--')
    ax1.fill_between(ep, historia.history['val_accuracy'],
                     alpha=0.1, color='tomato')
    ax1.set_title('Exactitud por época', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Época');  ax1.set_ylabel('Accuracy')
    ax1.legend(fontsize=9);  ax1.grid(alpha=0.3);  ax1.set_ylim(0, 1.05)

    # ── Curva Loss ────────────────────────────────────────────
    ax2 = fig.add_axes([0.33, 0.67, 0.24, 0.26])
    ax2.plot(ep, historia.history['loss'],
             color='royalblue', lw=2, label='Train')
    ax2.plot(ep, historia.history['val_loss'],
             color='tomato', lw=2, label='Val', linestyle='--')
    ax2.fill_between(ep, historia.history['val_loss'],
                     alpha=0.1, color='tomato')
    ax2.set_title('Pérdida por época', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Época');  ax2.set_ylabel('Loss')
    ax2.legend(fontsize=9);  ax2.grid(alpha=0.3)

    # ── Muestras del dataset (todas las clases, dinámico) ─────
    muestra_w = 0.044
    muestra_gap = 0.005
    muestra_x0 = 0.62
    for i, letra in enumerate(CLASES):          # itera CLASES dinámicamente
        ax = fig.add_axes([muestra_x0 + i * (muestra_w + muestra_gap),
                           0.67, muestra_w, 0.26])
        img = generar_imagen_letra(letra)
        ax.imshow(img, cmap='gray', vmin=0, vmax=255)
        color_borde = '#3498DB' if i < 5 else '#E67E22'   # azul=vocal, naranja=consonante
        ax.set_title(letra, fontsize=13, fontweight='bold', color='#2C3E50')
        ax.axis('off')
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(color_borde); s.set_linewidth(2)
    fig.text(0.62 + (NUM_CLASSES * (muestra_w + muestra_gap)) / 2,
             0.955, 'Muestras del dataset',
             fontsize=10, fontweight='bold', color='#2C3E50', ha='center')

    # ── Predicciones de prueba (10 columnas) ──────────────────
    # Una muestra por clase, distribuidas uniformemente en el ancho
    n_test  = NUM_CLASSES
    col_w   = 1.0 / n_test
    pad     = 0.008
    img_h   = 0.22
    bar_h   = 0.16
    img_y   = 0.35
    bar_y   = 0.12

    for col in range(n_test):
        letra_real = CLASES[col % NUM_CLASSES]
        img_arr    = generar_imagen_letra(letra_real)
        res        = predecir(modelo, img_arr)
        pred       = res['letra']
        conf       = res['confianza']
        ok         = (pred == letra_real)
        cb         = '#27ae60' if ok else '#e74c3c'

        x_pos = col * col_w + pad
        w_cel = col_w - 2 * pad

        # Imagen de la letra
        ax_i = fig.add_axes([x_pos, img_y, w_cel, img_h])
        ax_i.imshow(img_arr, cmap='gray', vmin=0, vmax=255)
        ax_i.set_title(f'Real: {letra_real}', fontsize=8, pad=2)
        ax_i.axis('off')
        for s in ax_i.spines.values():
            s.set_visible(True); s.set_color(cb); s.set_linewidth(3)
        sim = '✓' if ok else '✗'
        ax_i.text(0.5, -0.18, f'{sim} {pred} ({conf:.0%})',
                  transform=ax_i.transAxes, ha='center',
                  fontsize=8, color=cb, fontweight='bold')

        # Barras de probabilidad — dinámicas según NUM_CLASSES
        ax_b = fig.add_axes([x_pos, bar_y, w_cel, bar_h])
        probs_list = list(res['probabilidades'].values())
        bar_cols   = ['#2ecc71' if c == pred else '#AEB6BF' for c in CLASES]
        ax_b.bar(CLASES, probs_list, color=bar_cols,
                 edgecolor='white', linewidth=0.4)
        ax_b.set_ylim(0, 1)
        ax_b.tick_params(axis='x', labelsize=6, rotation=0)
        ax_b.set_yticks([0, 0.5, 1])
        ax_b.set_yticklabels(['0', '.5', '1'], fontsize=5)
        ax_b.grid(axis='y', alpha=0.3)
        ax_b.set_facecolor('#FDFEFE')

    fig.text(0.5, 0.60,
             'Predicciones de prueba  (verde = correcto | rojo = error)',
             ha='center', fontsize=11, fontweight='bold', color='#2C3E50')
    fig.text(0.5, 0.09,
             'Distribución de probabilidades por clase (softmax sobre 10 clases)',
             ha='center', fontsize=9, color='#7F8C8D')

    return fig


# ══════════════════════════════════════════════════════════════
# 8. PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════════

def main(modo: str = 'A'):
    """
    Ejecuta el pipeline completo.

    Args:
        modo : 'A' → entrenamiento desde cero (default)
               'B' → aprendizaje incremental sobre modelo de 5 clases
    """
    print("\n" + "=" * 65)
    print("   CLASIFICADOR DE LETRAS — Red Neuronal Convolucional")
    print(f"   Clases ({NUM_CLASSES}): {', '.join(CLASES)}")
    print(f"   Modo de entrenamiento: {'A — desde cero' if modo == 'A' else 'B — incremental'}")
    print("=" * 65)

    # ── [1] Dataset ───────────────────────────────────────────
    print("\n[1] Generando dataset sintético")
    X, y = generar_dataset()
    split = int(len(X) * 0.8)
    X_tr, X_v = X[:split], X[split:]
    y_tr, y_v = y[:split], y[split:]
    print(f"    Train: {len(X_tr)}  |  Val: {len(X_v)}")

    # ── [2] Modelo ────────────────────────────────────────────
    print("\n[2] Construyendo modelo")
    if modo == 'B':
        modelo = construir_modelo_incremental(RUTA_MODELO_BASE)
    else:
        modelo = construir_modelo()
        print(f"    Parámetros totales: {modelo.count_params():,}")
    modelo.summary(line_length=65,
                   print_fn=lambda s: print("    " + s))

    # ── [3] Entrenamiento ─────────────────────────────────────
    print(f"\n[3] Entrenando (máx {EPOCHS} épocas con early stopping)...")
    historia = entrenar_modelo(modelo, X_tr, y_tr, X_v, y_v)
    ep_r = len(historia.history['accuracy'])
    best = max(historia.history['val_accuracy'])
    print(f"    {ep_r} épocas  |  Mejor val_accuracy: {best:.4f} ({best*100:.1f}%)")

    # ── [4] Evaluación ────────────────────────────────────────
    print("\n[4] Evaluación final en validación")
    loss, acc = modelo.evaluate(X_v, y_v, verbose=0)
    print(f"    Loss: {loss:.4f}  |  Accuracy: {acc:.4f} ({acc*100:.1f}%)")

    # ── [5] Guardar modelo ────────────────────────────────────
    modelo.save(RUTA_MODELO_NUEVO)
    print(f"\n[5] Modelo guardado: {RUTA_MODELO_NUEVO}")

    # ── [6] Visualización principal ───────────────────────────
    print("\n[6] Generando visualización de entrenamiento...")
    fig = graficar_todo(historia, modelo)
    fig.savefig(RUTA_SALIDA, dpi=150,
                bbox_inches='tight', facecolor='#F8F9FA')
    plt.close('all')
    print(f"    Guardado: {RUTA_SALIDA}")

    # ── [7] Matriz de confusión ───────────────────────────────
    print("\n[7] Generando matriz de confusión...")
    fig_cm = matriz_confusion(modelo, X_v, y_v, normalizar=True)
    ruta_cm = RUTA_SALIDA.replace('.png', '_confusion.png')
    fig_cm.savefig(ruta_cm, dpi=150,
                   bbox_inches='tight', facecolor='#F8F9FA')
    plt.close('all')
    print(f"    Guardado: {ruta_cm}")

    # ── [8] Demo de predicción ────────────────────────────────
    print("\n[8] Demo de predecir()")
    print("    " + "-" * 56)
    aciertos = 0
    for letra in CLASES:                        # itera CLASES dinámicamente
        img = generar_imagen_letra(letra)
        res = predecir(modelo, img)
        ok  = (res['letra'] == letra)
        aciertos += ok
        sim = 'OK' if ok else 'X '
        top3 = sorted(res['probabilidades'].items(),
                      key=lambda kv: kv[1], reverse=True)[:3]
        top3_s = '  '.join(f"{c}:{p:.2f}" for c, p in top3)
        print(f"    [{sim}] Real:{letra}  Pred:{res['letra']}  "
              f"Conf:{res['confianza']:.1%}  |  Top-3: {top3_s}")
    print(f"\n    Aciertos en demo: {aciertos}/{NUM_CLASSES}")
    print("\n" + "=" * 65)
    print("  Pipeline completado exitosamente ✓")
    print("=" * 65 + "\n")
    return modelo


# ══════════════════════════════════════════════════════════════
# 9. API PÚBLICA
#    — compatible con el código original —
# ══════════════════════════════════════════════════════════════

def clasificar_desde_ruta(modelo, ruta: str) -> dict:
    """
    Clasifica una letra desde una imagen en disco.

    Compatible con el modelo de 5 vocales y con el de 10 letras.

    Ejemplo de uso:
        modelo = main('A')
        res = clasificar_desde_ruta(modelo, 'mi_letra_s.png')
        print(res['letra'], res['confianza'])
    """
    return predecir(modelo, ruta)


# ══════════════════════════════════════════════════════════════
# PUNTO DE ENTRADA
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    # Cambiar modo='B' para aprendizaje incremental
    # sobre el modelo de 5 vocales ya entrenado.
    modelo_entrenado = main(modo='A')