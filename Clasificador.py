"""
=============================================================
  CLASIFICADOR DE VOCALES CON RED NEURONAL CONVOLUCIONAL
=============================================================
  Arquitectura: CNN (Convolutional Neural Network)
  Clases      : A, E, I, O, U
  Input       : Imagen 64x64 en escala de grises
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

# ─────────────────────────────────────────────
# CONFIGURACION GLOBAL
# ─────────────────────────────────────────────
IMG_SIZE    = 64
NUM_CLASSES = 5
CLASES      = ['A', 'E', 'I', 'O', 'U']
EPOCHS      = 50
BATCH_SIZE  = 32
SAMPLES_PER_CLASS = 400


# ══════════════════════════════════════════════════════════════
# 1. GENERADOR DE DATOS SINTETICOS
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
    """Genera imagen sintetica con variaciones realistas."""
    img = Image.new('L', (size, size), color=255)
    draw = ImageDraw.Draw(img)

    font_size = np.random.randint(32, 54)
    font = cargar_fuente(font_size)
    x_off = np.random.randint(-5, 6)
    y_off = np.random.randint(-5, 6)
    color = np.random.randint(0, 50)

    bbox = draw.textbbox((0, 0), letra, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (size - tw) // 2 + x_off
    y = (size - th) // 2 + y_off
    draw.text((x, y), letra, fill=color, font=font)

    angle = np.random.uniform(-10, 10)
    img = img.rotate(angle, fillcolor=255, resample=Image.BILINEAR)

    if np.random.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=np.random.uniform(0.3, 1.0)))

    arr = np.array(img, dtype=np.float32)
    noise = np.random.normal(0, np.random.uniform(2, 10), arr.shape)
    arr = np.clip(arr + noise, 0, 255)
    factor = np.random.uniform(0.75, 1.05)
    arr = np.clip(arr * factor, 0, 255)

    return arr.astype(np.uint8)


def generar_dataset(samples_per_class: int = SAMPLES_PER_CLASS):
    print(f"  Generando {samples_per_class * NUM_CLASSES} imagenes...")
    X, y = [], []
    for idx, letra in enumerate(CLASES):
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
# ══════════════════════════════════════════════════════════════

def construir_modelo() -> tf.keras.Model:
    """
    CNN de tres bloques convolucionales + clasificador FC.

    Arquitectura resumida:
      INPUT (64,64,1)
        Bloque1: Conv32 -> BN -> ReLU -> Conv32 -> BN -> ReLU -> MaxPool -> Drop(0.25)
        Bloque2: Conv64 -> BN -> ReLU -> Conv64 -> BN -> ReLU -> MaxPool -> Drop(0.25)
        Bloque3: Conv128 -> BN -> ReLU -> GlobalAvgPool -> Drop(0.4)
        FC:      Dense(256) -> BN -> ReLU -> Drop(0.5)
                 Dense(128) -> ReLU -> Drop(0.3)
        OUTPUT:  Dense(5, softmax)
    """
    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="imagen_entrada")

    # Bloque 1
    x = layers.Conv2D(32, (3,3), padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(32, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)

    # Bloque 2
    x = layers.Conv2D(64, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)

    # Bloque 3
    x = layers.Conv2D(128, (3,3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)

    # Clasificador FC
    x = layers.Dense(256)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(NUM_CLASSES, activation='softmax', name="prediccion")(x)

    modelo = models.Model(inputs=inp, outputs=out, name="CNN_Vocales")
    modelo.compile(
        optimizer=optimizers.Adam(learning_rate=5e-4),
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
# 4. ENTRENAMIENTO
# ══════════════════════════════════════════════════════════════

def entrenar_modelo(modelo, X_train, y_train, X_val, y_val):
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
# 5. INTERFAZ DE PREDICCION
# ══════════════════════════════════════════════════════════════

def preprocesar_imagen(entrada) -> np.ndarray:
    """
    Preprocesa una imagen para la red neuronal.

    Acepta:
      - str       : ruta a archivo de imagen
      - np.ndarray: array (H,W) o (H,W,C)
      - PIL.Image : imagen PIL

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
    Clasifica una imagen de vocal.

    Args:
        modelo : modelo Keras entrenado
        imagen : ruta (str), np.ndarray o PIL.Image

    Returns:
        {
          'letra'          : 'A',
          'confianza'      : 0.987,
          'probabilidades' : {'A': 0.987, 'E': 0.005, ...}
        }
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
# 6. VISUALIZACION
# ══════════════════════════════════════════════════════════════

def graficar_todo(historia, modelo):
    fig = plt.figure(figsize=(20, 14))
    fig.patch.set_facecolor('#F8F9FA')

    val_acc = max(historia.history['val_accuracy'])
    fig.suptitle(
        f'Clasificador de Vocales — CNN  |  Val Accuracy: {val_acc*100:.1f}%',
        fontsize=17, fontweight='bold', y=0.98
    )

    # Curva Accuracy
    ax1 = fig.add_axes([0.05, 0.62, 0.27, 0.28])
    ep  = range(1, len(historia.history['accuracy']) + 1)
    ax1.plot(ep, historia.history['accuracy'],     color='royalblue', lw=2, label='Train')
    ax1.plot(ep, historia.history['val_accuracy'], color='tomato',    lw=2, label='Val', linestyle='--')
    ax1.fill_between(ep, historia.history['val_accuracy'], alpha=0.1, color='tomato')
    ax1.set_title('Exactitud por epoca', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epoca'); ax1.set_ylabel('Accuracy')
    ax1.legend(fontsize=9); ax1.grid(alpha=0.3); ax1.set_ylim(0, 1.05)

    # Curva Loss
    ax2 = fig.add_axes([0.38, 0.62, 0.27, 0.28])
    ax2.plot(ep, historia.history['loss'],     color='royalblue', lw=2, label='Train')
    ax2.plot(ep, historia.history['val_loss'], color='tomato',    lw=2, label='Val', linestyle='--')
    ax2.fill_between(ep, historia.history['val_loss'], alpha=0.1, color='tomato')
    ax2.set_title('Perdida por epoca', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Epoca'); ax2.set_ylabel('Loss')
    ax2.legend(fontsize=9); ax2.grid(alpha=0.3)

    # Muestras del dataset
    for i, letra in enumerate(CLASES):
        ax = fig.add_axes([0.70 + i * 0.058, 0.62, 0.050, 0.28])
        img = generar_imagen_letra(letra)
        ax.imshow(img, cmap='gray', vmin=0, vmax=255)
        ax.set_title(letra, fontsize=14, fontweight='bold', color='#2C3E50')
        ax.axis('off')
        for s in ax.spines.values():
            s.set_visible(True); s.set_color('#3498DB'); s.set_linewidth(2)
    fig.text(0.745, 0.935, 'Muestras del dataset', fontsize=11,
             fontweight='bold', color='#2C3E50', ha='center')

    # Predicciones de prueba
    n_test = 10
    for col in range(n_test):
        letra_real = CLASES[col % NUM_CLASSES]
        img_arr    = generar_imagen_letra(letra_real)
        res        = predecir(modelo, img_arr)
        pred       = res['letra']
        conf       = res['confianza']
        ok         = pred == letra_real
        cb         = '#27ae60' if ok else '#e74c3c'

        ax_i = fig.add_axes([0.02 + col * 0.097, 0.30, 0.085, 0.24])
        ax_i.imshow(img_arr, cmap='gray', vmin=0, vmax=255)
        ax_i.set_title(f'Real: {letra_real}', fontsize=9, pad=3)
        ax_i.axis('off')
        for s in ax_i.spines.values():
            s.set_visible(True); s.set_color(cb); s.set_linewidth(3)
        sim = 'OK' if ok else 'X'
        ax_i.text(0.5, -0.14, f'{sim}: {pred} ({conf:.0%})',
                  transform=ax_i.transAxes, ha='center',
                  fontsize=8, color=cb, fontweight='bold')

        ax_b = fig.add_axes([0.02 + col * 0.097, 0.08, 0.085, 0.18])
        probs_list = list(res['probabilidades'].values())
        bar_cols   = ['#2ecc71' if c == pred else '#AEB6BF' for c in CLASES]
        ax_b.bar(CLASES, probs_list, color=bar_cols, edgecolor='white', linewidth=0.5)
        ax_b.set_ylim(0, 1)
        ax_b.tick_params(axis='x', labelsize=7)
        ax_b.set_yticks([0, 0.5, 1])
        ax_b.set_yticklabels(['0', '.5', '1'], fontsize=6)
        ax_b.grid(axis='y', alpha=0.3)
        ax_b.set_facecolor('#FDFEFE')

    fig.text(0.5, 0.57, 'Predicciones de prueba  (verde = correcto | rojo = error)',
             ha='center', fontsize=11, fontweight='bold', color='#2C3E50')
    fig.text(0.5, 0.04, 'Distribucion de probabilidades por clase',
             ha='center', fontsize=10, color='#7F8C8D')
    return fig


# ══════════════════════════════════════════════════════════════
# 7. PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════════

def main():
    print("\n" + "="*60)
    print("   CLASIFICADOR DE VOCALES — Red Neuronal Convolucional")
    print("="*60)

    print("\n[1] Generando dataset sintetico")
    X, y = generar_dataset()
    split = int(len(X) * 0.8)
    X_tr, X_v = X[:split], X[split:]
    y_tr, y_v = y[:split], y[split:]
    print(f"    Train: {len(X_tr)}  Val: {len(X_v)}")

    print("\n[2] Construyendo arquitectura CNN")
    modelo = construir_modelo()
    print(f"    Parametros totales: {modelo.count_params():,}")
    modelo.summary(line_length=62, print_fn=lambda s: print("    " + s))

    print(f"\n[3] Entrenando (max {EPOCHS} epocas con early stopping)...")
    historia = entrenar_modelo(modelo, X_tr, y_tr, X_v, y_v)
    ep_r  = len(historia.history['accuracy'])
    best  = max(historia.history['val_accuracy'])
    print(f"    {ep_r} epocas  |  Mejor val_accuracy: {best:.4f} ({best*100:.1f}%)")

    print("\n[4] Evaluacion final en validacion")
    loss, acc = modelo.evaluate(X_v, y_v, verbose=0)
    print(f"    Loss: {loss:.4f}  |  Accuracy: {acc:.4f} ({acc*100:.1f}%)")

    print("\n[5] Generando visualizacion...")
    modelo.save(r'C:\Users\walmart\Downloads\Red neuronal\modelo_vocales.keras')
    fig = graficar_todo(historia, modelo)
    out = r'C:\Users\walmart\Downloads\Red neuronal\clasificador_vocales.png'
    fig.savefig(out, dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
    plt.close('all')
    print(f"    Guardado: {out}")

    print("\n[6] Demo de la funcion predecir()")
    print("    " + "-"*52)
    aciertos = 0
    for letra in CLASES:
        img = generar_imagen_letra(letra)
        res = predecir(modelo, img)
        ok  = res['letra'] == letra
        aciertos += ok
        sim = 'OK' if ok else 'X '
        probs_s = "  ".join(f"{c}:{res['probabilidades'][c]:.2f}" for c in CLASES)
        print(f"    [{sim}] Real:{letra}  Pred:{res['letra']}  "
              f"Conf:{res['confianza']:.1%}  |  {probs_s}")
    print(f"\n    Aciertos en demo: {aciertos}/{NUM_CLASSES}")
    print("\n" + "="*60)
    print("  Pipeline completado exitosamente")
    print("="*60 + "\n")
    return modelo


# ══════════════════════════════════════════════════════════════
# 8. API PUBLICA
# ══════════════════════════════════════════════════════════════

def clasificar_desde_ruta(modelo, ruta: str) -> dict:
    """
    Clasifica una vocal desde una imagen en disco.

    Ejemplo de uso:
        modelo = main()
        res = clasificar_desde_ruta(modelo, 'mi_letra_a.png')
        print(res['letra'], res['confianza'])
    """
    return predecir(modelo, ruta)


if __name__ == '__main__':
    modelo_entrenado = main()