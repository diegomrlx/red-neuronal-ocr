"""
=============================================================
  CLASIFICADOR — GRUPO 2: D, P, R, X, H
  Red Neuronal Convolucional (CNN)
=============================================================
  Optimizado para 8 GB RAM:
    · SAMPLES_PER_CLASS reducido a 250 (era 400)
    · BATCH_SIZE reducido a 16 (era 32)
    · Generación en lotes con gc.collect()
    · float16 en dataset para reducir memoria ~50%
    · GlobalAveragePooling en lugar de Flatten
    · mixed_precision desactivado (estabilidad CPU)
=============================================================
"""

import os, gc
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings, itertools
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import confusion_matrix

# ─────────────────────────────────────────────
# CONFIGURACIÓN GLOBAL
# ─────────────────────────────────────────────
IMG_SIZE          = 64
NUM_CLASSES       = 5
CLASES            = ['D', 'P', 'R', 'X', 'H']

# ── Parámetros reducidos para 8 GB RAM ────────
SAMPLES_PER_CLASS = 350     # 400 original → 350  (1750 imágenes totales)
BATCH_SIZE        = 16      # 32 original  → 16
EPOCHS            = 40      # suficiente con early stopping

RUTA_SALIDA       = r'C:\Users\walmart\Downloads\Red neuronal\clasificador_DPRHX.png'
RUTA_CONFUSION    = r'C:\Users\walmart\Downloads\Red neuronal\confusion_DPRHX.png'
RUTA_MODELO       = r'C:\Users\walmart\Downloads\Red neuronal\modelo_DPRHX.keras'


# ══════════════════════════════════════════════════════════════
# 1. GENERADOR DE DATOS — con liberación de memoria por lote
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
    """
    Genera imagen sintética con variaciones realistas.
    Retorna uint8 (sin normalizar) para ahorrar RAM en el buffer.
    """
    img  = Image.new('L', (size, size), color=255)
    draw = ImageDraw.Draw(img)

    font_size = np.random.randint(32, 54)
    font      = cargar_fuente(font_size)
    x_off     = np.random.randint(-5, 6)
    y_off     = np.random.randint(-5, 6)
    color     = np.random.randint(0, 50)

    bbox      = draw.textbbox((0, 0), letra, font=font)
    tw, th    = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x         = (size - tw) // 2 + x_off
    y         = (size - th) // 2 + y_off
    draw.text((x, y), letra, fill=color, font=font)

    angle = np.random.uniform(-10, 10)
    img   = img.rotate(angle, fillcolor=255, resample=Image.BILINEAR)

    if np.random.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(
            radius=np.random.uniform(0.3, 1.0)))

    arr    = np.array(img, dtype=np.float32)
    noise  = np.random.normal(0, np.random.uniform(2, 10), arr.shape)
    arr    = np.clip(arr + noise, 0, 255)
    factor = np.random.uniform(0.75, 1.05)
    arr    = np.clip(arr * factor, 0, 255)
    return arr.astype(np.uint8)


def generar_dataset(samples_per_class: int = SAMPLES_PER_CLASS):
    """
    Genera el dataset por clase y libera memoria entre clases.
    Usa float16 en disco para reducir footprint ~50% vs float32.
    """
    total = samples_per_class * NUM_CLASSES
    print(f"  Generando {total} imágenes "
          f"({NUM_CLASSES} clases × {samples_per_class})  [RAM-safe]")

    X_list, y_list = [], []

    for idx, letra in enumerate(CLASES):
        imgs = []
        for _ in range(samples_per_class):
            imgs.append(generar_imagen_letra(letra))
        # Convierte a float16 para ahorrar RAM
        bloque = (np.stack(imgs, axis=0).astype(np.float16)) / 255.0
        X_list.append(bloque)
        y_list.append(np.full(samples_per_class, idx, dtype=np.int32))
        del imgs
        gc.collect()
        print(f"    [{idx+1}/{NUM_CLASSES}] '{letra}' generado")

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    del X_list, y_list
    gc.collect()

    # Añadir canal y permutar
    X = X[..., np.newaxis]                    # (N, 64, 64, 1)  float16
    perm = np.random.permutation(len(X))
    return X[perm], y[perm]


# ══════════════════════════════════════════════════════════════
# 2. ARQUITECTURA CNN — idéntica al proyecto original
#    Solo NUM_CLASSES cambia en la última capa
# ══════════════════════════════════════════════════════════════

def construir_modelo() -> tf.keras.Model:
    """
    Misma arquitectura 3-bloques que los modelos anteriores.

    Nota softmax: distribuye probabilidad sobre NUM_CLASSES=5 clases.
    GlobalAveragePooling2D evita Flatten gigante → menor uso de RAM.

    loss='sparse_categorical_crossentropy' acepta etiquetas enteras
    (0-4) y escala automáticamente con cualquier NUM_CLASSES.
    """
    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="entrada")

    # Bloque 1 — 32 filtros
    x = layers.Conv2D(32, (3,3), padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(32, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)

    # Bloque 2 — 64 filtros
    x = layers.Conv2D(64, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)

    # Bloque 3 — 128 filtros + GlobalAvgPool (sin Flatten → RAM ↓)
    x = layers.Conv2D(128, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)

    # Clasificador FC
    x   = layers.Dense(256)(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Activation('relu')(x)
    x   = layers.Dropout(0.5)(x)
    x   = layers.Dense(128, activation='relu')(x)
    x   = layers.Dropout(0.3)(x)
    out = layers.Dense(NUM_CLASSES, activation='softmax',
                       name="prediccion")(x)

    modelo = models.Model(inputs=inp, outputs=out, name="CNN_DPRHX")
    modelo.compile(
        optimizer=optimizers.Adam(learning_rate=5e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return modelo


# ══════════════════════════════════════════════════════════════
# 3. DATA AUGMENTATION — ligero para no saturar CPU
# ══════════════════════════════════════════════════════════════

def augment(x, y):
    # Cast a float32 dentro del grafo TF (los datos llegan como float16)
    x = tf.cast(x, tf.float32)
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_brightness(x, max_delta=0.1)
    x = tf.image.random_contrast(x, 0.85, 1.15)
    x = tf.clip_by_value(x, 0.0, 1.0)
    return x, y


# ══════════════════════════════════════════════════════════════
# 4. ENTRENAMIENTO — pipeline tf.data RAM-amigable
# ══════════════════════════════════════════════════════════════

def entrenar_modelo(modelo, X_train, y_train, X_val, y_val):
    """
    Usa tf.data con prefetch para procesar en streaming
    y no mantener el dataset completo en RAM durante el entrenamiento.
    """
    ds_train = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(len(X_train), reshuffle_each_iteration=True)
        .map(augment, num_parallel_calls=2)   # 2 workers, no AUTOTUNE
        .batch(BATCH_SIZE)
        .prefetch(2)                           # prefetch conservador
    )
    ds_val = (
        tf.data.Dataset.from_tensor_slices((X_val, y_val))
        .map(lambda x, y: (tf.cast(x, tf.float32), y))
        .batch(BATCH_SIZE)
        .prefetch(2)
    )

    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=10,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=5, min_lr=1e-6, verbose=0),
    ]

    historia = modelo.fit(
        ds_train,
        validation_data=ds_val,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )
    return historia


# ══════════════════════════════════════════════════════════════
# 5. PREDICCIÓN — sin cambios estructurales
# ══════════════════════════════════════════════════════════════

def preprocesar_imagen(entrada) -> np.ndarray:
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
    Clasifica una imagen. Compatible con cualquier tamaño de CLASES.

    Returns:
        { 'letra': 'D', 'confianza': 0.91,
          'probabilidades': {'D':0.91, 'P':0.03, ...} }
    """
    tensor = preprocesar_imagen(imagen)
    probs  = modelo.predict(tensor, verbose=0)[0]
    idx    = int(np.argmax(probs))
    return {
        'letra'          : CLASES[idx],
        'confianza'      : float(probs[idx]),
        'probabilidades' : {c: float(p) for c, p in zip(CLASES, probs)},
    }


# ══════════════════════════════════════════════════════════════
# 6. MATRIZ DE CONFUSIÓN
# ══════════════════════════════════════════════════════════════

def matriz_confusion(modelo, X_val: np.ndarray, y_val: np.ndarray,
                     normalizar: bool = True) -> plt.Figure:
    """Calcula y visualiza la matriz de confusión."""
    print("  Calculando predicciones para matriz de confusión...")

    # Predice en lotes pequeños para no saturar RAM
    y_pred_probs = modelo.predict(
        tf.cast(X_val, tf.float32), batch_size=BATCH_SIZE, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    cm = confusion_matrix(y_val, y_pred,
                          labels=list(range(NUM_CLASSES)))

    if normalizar:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot  = np.where(row_sums > 0,
                            cm.astype(float) / row_sums, 0.0)
        fmt, titulo = '.0%', 'Matriz de Confusión (normalizada)'
    else:
        cm_plot, fmt = cm, 'd'
        titulo = 'Matriz de Confusión (conteos)'

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor('#F8F9FA')
    ax.set_facecolor('#F8F9FA')

    im = ax.imshow(cm_plot, interpolation='nearest',
                   cmap=plt.cm.Blues,
                   vmin=0, vmax=(1.0 if normalizar else cm_plot.max()))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(NUM_CLASSES)
    ax.set_xticks(ticks); ax.set_xticklabels(CLASES, fontsize=13)
    ax.set_yticks(ticks); ax.set_yticklabels(CLASES, fontsize=13)

    thresh = cm_plot.max() / 2.0
    for i, j in itertools.product(range(NUM_CLASSES), range(NUM_CLASSES)):
        v = cm_plot[i, j]
        t = f'{v:.0%}' if normalizar else str(int(v))
        ax.text(j, i, t, ha='center', va='center', fontsize=10,
                color='white' if v > thresh else '#2C3E50',
                fontweight='bold')

    ax.set_ylabel('Clase real',     fontsize=12, fontweight='bold')
    ax.set_xlabel('Clase predicha', fontsize=12, fontweight='bold')
    ax.set_title(titulo,            fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    return fig


# ══════════════════════════════════════════════════════════════
# 7. VISUALIZACIÓN — adaptada a 5 clases, layout ligero
# ══════════════════════════════════════════════════════════════

def graficar_todo(historia, modelo) -> plt.Figure:
    """Panel de resultados. Figura más pequeña para ahorrar RAM."""
    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor('#F8F9FA')

    val_acc = max(historia.history['val_accuracy'])
    fig.suptitle(
        f'Clasificador Grupo 2 (D P R X H) — CNN  |  '
        f'Val Accuracy: {val_acc*100:.1f}%',
        fontsize=15, fontweight='bold', y=0.98
    )

    # ── Curva Accuracy ────────────────────────────────────────
    ax1 = fig.add_axes([0.05, 0.63, 0.26, 0.28])
    ep  = range(1, len(historia.history['accuracy']) + 1)
    ax1.plot(ep, historia.history['accuracy'],
             color='royalblue', lw=2, label='Train')
    ax1.plot(ep, historia.history['val_accuracy'],
             color='tomato', lw=2, label='Val', linestyle='--')
    ax1.fill_between(ep, historia.history['val_accuracy'],
                     alpha=0.1, color='tomato')
    ax1.set_title('Exactitud por época', fontsize=11, fontweight='bold')
    ax1.set_xlabel('Época'); ax1.set_ylabel('Accuracy')
    ax1.legend(fontsize=9); ax1.grid(alpha=0.3); ax1.set_ylim(0, 1.05)

    # ── Curva Loss ────────────────────────────────────────────
    ax2 = fig.add_axes([0.37, 0.63, 0.26, 0.28])
    ax2.plot(ep, historia.history['loss'],
             color='royalblue', lw=2, label='Train')
    ax2.plot(ep, historia.history['val_loss'],
             color='tomato', lw=2, label='Val', linestyle='--')
    ax2.fill_between(ep, historia.history['val_loss'],
                     alpha=0.1, color='tomato')
    ax2.set_title('Pérdida por época', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Época'); ax2.set_ylabel('Loss')
    ax2.legend(fontsize=9); ax2.grid(alpha=0.3)

    # ── Muestras del dataset (5 clases, compactas) ────────────
    muestra_x0 = 0.70
    muestra_w  = 0.054
    muestra_gap = 0.004
    for i, letra in enumerate(CLASES):
        ax = fig.add_axes([muestra_x0 + i*(muestra_w+muestra_gap),
                           0.63, muestra_w, 0.28])
        img = generar_imagen_letra(letra)
        ax.imshow(img, cmap='gray', vmin=0, vmax=255)
        ax.set_title(letra, fontsize=13, fontweight='bold', color='#2C3E50')
        ax.axis('off')
        for s in ax.spines.values():
            s.set_visible(True); s.set_color('#E67E22'); s.set_linewidth(2)
    fig.text(0.70 + (NUM_CLASSES*(muestra_w+muestra_gap))/2,
             0.94, 'Muestras',
             fontsize=10, fontweight='bold', color='#2C3E50', ha='center')

    # ── Predicciones de prueba (5 columnas) ───────────────────
    col_w = 1.0 / NUM_CLASSES
    pad   = 0.010

    for col in range(NUM_CLASSES):
        letra_real = CLASES[col]
        img_arr    = generar_imagen_letra(letra_real)
        res        = predecir(modelo, img_arr)
        pred, conf = res['letra'], res['confianza']
        ok         = (pred == letra_real)
        cb         = '#27ae60' if ok else '#e74c3c'

        x_pos = col * col_w + pad
        w_cel = col_w - 2 * pad

        ax_i = fig.add_axes([x_pos, 0.33, w_cel, 0.24])
        ax_i.imshow(img_arr, cmap='gray', vmin=0, vmax=255)
        ax_i.set_title(f'Real: {letra_real}', fontsize=9, pad=2)
        ax_i.axis('off')
        for s in ax_i.spines.values():
            s.set_visible(True); s.set_color(cb); s.set_linewidth(3)
        sim = '✓' if ok else '✗'
        ax_i.text(0.5, -0.18, f'{sim} {pred} ({conf:.0%})',
                  transform=ax_i.transAxes, ha='center',
                  fontsize=9, color=cb, fontweight='bold')

        ax_b = fig.add_axes([x_pos, 0.10, w_cel, 0.20])
        probs_list = list(res['probabilidades'].values())
        bar_cols   = ['#2ecc71' if c == pred else '#AEB6BF' for c in CLASES]
        ax_b.bar(CLASES, probs_list, color=bar_cols,
                 edgecolor='white', linewidth=0.5)
        ax_b.set_ylim(0, 1)
        ax_b.tick_params(axis='x', labelsize=9)
        ax_b.set_yticks([0, 0.5, 1])
        ax_b.set_yticklabels(['0', '.5', '1'], fontsize=7)
        ax_b.grid(axis='y', alpha=0.3)
        ax_b.set_facecolor('#FDFEFE')

    fig.text(0.5, 0.60,
             'Predicciones de prueba  (verde = correcto | rojo = error)',
             ha='center', fontsize=11, fontweight='bold', color='#2C3E50')
    fig.text(0.5, 0.07,
             'Distribución de probabilidades por clase (softmax sobre 5 clases)',
             ha='center', fontsize=9, color='#7F8C8D')
    return fig


# ══════════════════════════════════════════════════════════════
# 8. PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*60)
    print("  CLASIFICADOR GRUPO 2: D, P, R, X, H")
    print("  Optimizado para 8 GB RAM")
    print("="*60)

    # ── [1] Dataset ───────────────────────────────────────────
    print("\n[1] Generando dataset sintético")
    X, y = generar_dataset()
    split   = int(len(X) * 0.8)
    X_tr, X_v = X[:split], X[split:]
    y_tr, y_v = y[:split], y[split:]
    print(f"    Train: {len(X_tr)}  |  Val: {len(X_v)}")
    print(f"    RAM aprox. dataset: "
          f"{X.nbytes / 1024**2:.1f} MB (float16)")

    # Liberar copia completa
    del X, y
    gc.collect()

    # ── [2] Modelo ────────────────────────────────────────────
    print("\n[2] Construyendo arquitectura CNN")
    modelo = construir_modelo()
    print(f"    Parámetros totales: {modelo.count_params():,}")
    modelo.summary(line_length=62,
                   print_fn=lambda s: print("    " + s))

    # ── [3] Entrenamiento ─────────────────────────────────────
    print(f"\n[3] Entrenando (máx {EPOCHS} épocas + early stopping)...")
    historia = entrenar_modelo(modelo, X_tr, y_tr, X_v, y_v)
    ep_r = len(historia.history['accuracy'])
    best = max(historia.history['val_accuracy'])
    print(f"    {ep_r} épocas  |  Mejor val_accuracy: {best:.4f} ({best*100:.1f}%)")

    # ── [4] Evaluación ────────────────────────────────────────
    print("\n[4] Evaluación final en validación")
    X_v_f32 = tf.cast(X_v, tf.float32)
    loss, acc = modelo.evaluate(X_v_f32, y_v,
                                batch_size=BATCH_SIZE, verbose=0)
    print(f"    Loss: {loss:.4f}  |  Accuracy: {acc:.4f} ({acc*100:.1f}%)")

    # ── [5] Guardar modelo ────────────────────────────────────
    modelo.save(RUTA_MODELO)
    print(f"\n[5] Modelo guardado: {RUTA_MODELO}")

    # ── [6] Visualización ─────────────────────────────────────
    print("\n[6] Generando panel de visualización...")
    fig = graficar_todo(historia, modelo)
    fig.savefig(RUTA_SALIDA, dpi=120,           # dpi reducido: 150→120
                bbox_inches='tight', facecolor='#F8F9FA')
    plt.close('all')
    gc.collect()
    print(f"    Guardado: {RUTA_SALIDA}")

    # ── [7] Matriz de confusión ───────────────────────────────
    print("\n[7] Generando matriz de confusión...")
    fig_cm = matriz_confusion(modelo, X_v, y_v, normalizar=True)
    fig_cm.savefig(RUTA_CONFUSION, dpi=120,
                   bbox_inches='tight', facecolor='#F8F9FA')
    plt.close('all')
    gc.collect()
    print(f"    Guardado: {RUTA_CONFUSION}")

    # ── [8] Demo de predicción ────────────────────────────────
    print("\n[8] Demo de predecir()")
    print("    " + "-"*50)
    aciertos = 0
    for letra in CLASES:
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
    print("\n" + "="*60)
    print("  Pipeline completado ✓")
    print("="*60 + "\n")
    return modelo


# ══════════════════════════════════════════════════════════════
# 9. API PÚBLICA — compatible con los modelos anteriores
# ══════════════════════════════════════════════════════════════

def clasificar_desde_ruta(modelo, ruta: str) -> dict:
    """
    Clasifica una letra desde una imagen en disco.

    Ejemplo:
        modelo = main()
        res = clasificar_desde_ruta(modelo, 'letra_r.png')
        print(res['letra'], res['confianza'])
    """
    return predecir(modelo, ruta)


if __name__ == '__main__':
    modelo_entrenado = main()