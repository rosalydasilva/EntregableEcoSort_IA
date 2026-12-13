
from pathlib import Path
import csv
import os

import cv2
import numpy as np
import tensorflow as tf


# ==================================================
# ECOSORT AI - TAREA 03 / HT-04
# OpenCV, Keras, TensorFlow Lite y TinyML
# ==================================================

BASE = Path(__file__).resolve().parent.parent
CARPETA_TAREA = Path(__file__).resolve().parent

CARPETA_IMAGENES = CARPETA_TAREA / "imagenes"
CARPETA_IMAGENES.mkdir(parents=True, exist_ok=True)

CARPETA_PAPEL = (
    BASE / "Tarea02" / "Entrenamiento" / "Papel"
)

MODELO_KERAS = CARPETA_TAREA / "peso_papel.keras"
MODELO_TFLITE = CARPETA_TAREA / "peso_papel.tflite"

AREA_MINIMA = 100.0
AREA_MAXIMA = 1000.0

AREAS_PRUEBA = [200, 500, 900]


# ==================================================
# FUNCIONES AUXILIARES
# ==================================================

def guardar_imagen(ruta, imagen):
    """Guarda una imagen y comprueba que se haya escrito."""

    correcto = cv2.imwrite(str(ruta), imagen)

    if not correcto:
        raise IOError(
            f"No se pudo guardar la imagen: {ruta}"
        )


def solicitar_area():
    """Solicita un área válida entre 100 y 1000 cm2."""

    while True:

        entrada = input(
            "\nIngresa el area del papel "
            "(100-1000 cm2) [250]: "
        ).strip()

        if entrada == "":
            entrada = "250"

        try:
            area = float(entrada)

        except ValueError:
            print(
                "ERROR: introduce un valor numerico valido."
            )
            continue

        if not np.isfinite(area):
            print(
                "ERROR: el area debe ser un numero finito."
            )
            continue

        if not AREA_MINIMA <= area <= AREA_MAXIMA:
            print(
                f"ERROR: el area debe estar entre "
                f"{AREA_MINIMA:.0f} y {AREA_MAXIMA:.0f} cm2."
            )
            continue

        print(f"Area valida: {area:.2f} cm2")
        return area


# ==================================================
# 1. VERIFICAR RECURSOS
# ==================================================

print("\n==========================================")
print("          ECOSORT AI - TAREA 03")
print("     OPENCV, KERAS Y TENSORFLOW LITE")
print("==========================================")

print("OpenCV:", cv2.__version__)
print("TensorFlow:", tf.__version__)
print("NumPy:", np.__version__)

if not CARPETA_PAPEL.is_dir():
    raise FileNotFoundError(
        f"No existe la carpeta: {CARPETA_PAPEL}"
    )

if not MODELO_KERAS.is_file():
    raise FileNotFoundError(
        f"No se encontro el modelo Keras: {MODELO_KERAS}"
    )

if not MODELO_TFLITE.is_file():
    raise FileNotFoundError(
        f"No se encontro el modelo TFLite: {MODELO_TFLITE}"
    )


# ==================================================
# 2. SELECCIONAR FOTOGRAFIA DE PAPEL
# ==================================================

extensiones = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}

fotografias = sorted(
    archivo
    for archivo in CARPETA_PAPEL.iterdir()
    if archivo.is_file()
    and archivo.suffix.lower() in extensiones
)

if not fotografias:
    raise FileNotFoundError(
        "No hay fotografias en Entrenamiento/Papel."
    )

ruta_original = fotografias[0]

print("\n===== IMAGEN SELECCIONADA =====")
print("Archivo:", ruta_original.name)

# Leer fotografía en color.

imagen = cv2.imread(
    str(ruta_original),
    cv2.IMREAD_COLOR
)

if imagen is None:
    raise ValueError(
        "OpenCV no pudo leer la fotografia."
    )

# Guardar original.

ruta_guardado_original = (
    CARPETA_IMAGENES / "original.jpg"
)

guardar_imagen(
    ruta_guardado_original,
    imagen
)


# ==================================================
# 3. PROCESAMIENTO CON OPENCV
# ==================================================

print("\n===== PROCESAMIENTO DE IMAGEN =====")

# Redimensionar a 640 x 480.

redimensionada = cv2.resize(
    imagen,
    (640, 480),
    interpolation=cv2.INTER_AREA
)

ruta_redimensionada = (
    CARPETA_IMAGENES / "redimensionada.jpg"
)

guardar_imagen(
    ruta_redimensionada,
    redimensionada
)

# Conversión a escala de grises.

gris = cv2.cvtColor(
    redimensionada,
    cv2.COLOR_BGR2GRAY
)

ruta_gris = (
    CARPETA_IMAGENES / "imagen_gris.jpg"
)

guardar_imagen(
    ruta_gris,
    gris
)

# Imagen binaria complementaria mediante Otsu.

_, binaria = cv2.threshold(
    gris,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

ruta_binaria = (
    CARPETA_IMAGENES / "imagen_binaria.jpg"
)

guardar_imagen(
    ruta_binaria,
    binaria
)

print("Imagen original:", imagen.shape)
print("Imagen redimensionada:", redimensionada.shape)
print("Imagen en escala de grises:", gris.shape)

print("Original guardada:", ruta_guardado_original)
print("Redimensionada guardada:", ruta_redimensionada)
print("Grises guardada:", ruta_gris)
print("Binaria guardada:", ruta_binaria)


# ==================================================
# 4. INGRESAR AREA MANUALMENTE
# ==================================================

print("\n===== INGRESO DEL AREA =====")

area = solicitar_area()

# Importante:
# El área se introduce manualmente.
# OpenCV procesa la fotografía, pero no mide
# automáticamente las dimensiones del papel.


# ==================================================
# 5. CARGAR MODELO KERAS
# ==================================================

print("\n===== CARGANDO MODELO KERAS =====")

modelo = tf.keras.models.load_model(
    MODELO_KERAS,
    compile=False
)

def predecir_keras(valor_area):
    """Ejecuta una predicción real con Keras."""

    entrada = np.array(
        [[valor_area]],
        dtype=np.float32
    )

    salida = modelo.predict(
        entrada,
        verbose=0
    )

    valores = np.asarray(salida).reshape(-1)

    if valores.size != 1:
        raise ValueError(
            "El modelo Keras no devolvio una salida escalar."
        )

    prediccion = float(valores[0])

    if not np.isfinite(prediccion):
        raise ValueError(
            "Keras produjo una prediccion no valida."
        )

    return prediccion


# ==================================================
# 6. CARGAR MODELO TENSORFLOW LITE
# ==================================================

print("\n===== CARGANDO MODELO TFLITE =====")

interpreter = tf.lite.Interpreter(
    model_path=str(MODELO_TFLITE)
)

interpreter.allocate_tensors()

detalle_entrada = (
    interpreter.get_input_details()[0]
)

detalle_salida = (
    interpreter.get_output_details()[0]
)

print("Forma de entrada:", detalle_entrada["shape"])
print("Tipo de entrada:", detalle_entrada["dtype"])
print("Forma de salida:", detalle_salida["shape"])
print("Tipo de salida:", detalle_salida["dtype"])


def predecir_tflite(valor_area):
    """Ejecuta una inferencia local con TensorFlow Lite."""

    dtype_entrada = detalle_entrada["dtype"]

    forma_entrada = tuple(
        int(x) for x in detalle_entrada["shape"]
    )

    if np.prod(forma_entrada) != 1:
        raise ValueError(
            "La forma de entrada TFLite no corresponde "
            "a una sola variable de área."
        )

    # Preparar valor para el tipo de entrada.

    if np.issubdtype(dtype_entrada, np.integer):

        escala, cero = (
            detalle_entrada["quantization"]
        )

        if escala <= 0:
            raise ValueError(
                "La escala de cuantizacion de entrada no es valida."
            )

        valor = np.round(
            valor_area / escala + cero
        )

        limites = np.iinfo(dtype_entrada)

        valor = np.clip(
            valor,
            limites.min,
            limites.max
        )

    else:

        valor = valor_area

    datos_entrada = np.full(
        forma_entrada,
        valor,
        dtype=dtype_entrada
    )

    interpreter.set_tensor(
        detalle_entrada["index"],
        datos_entrada
    )

    interpreter.invoke()

    salida = interpreter.get_tensor(
        detalle_salida["index"]
    )

    if salida.size != 1:
        raise ValueError(
            "TFLite no devolvio una salida escalar."
        )

    prediccion = float(
        salida.reshape(-1)[0]
    )

    # Descuantizar salida cuando sea necesario.

    if np.issubdtype(
        detalle_salida["dtype"],
        np.integer
    ):

        escala, cero = (
            detalle_salida["quantization"]
        )

        if escala <= 0:
            raise ValueError(
                "La escala de cuantizacion de salida no es valida."
            )

        prediccion = (
            prediccion - cero
        ) * escala

    if not np.isfinite(prediccion):
        raise ValueError(
            "TFLite produjo una prediccion no valida."
        )

    return prediccion


# ==================================================
# 7. ESTIMACION DEL PESO PARA LA IMAGEN
# ==================================================

print("\n===== ESTIMACION DEL PESO =====")

peso_keras_imagen = predecir_keras(area)
peso_tflite_imagen = predecir_tflite(area)

print(f"Area ingresada: {area:.2f} cm2")
print(f"Peso Keras: {peso_keras_imagen:.6f} g")
print(f"Peso TFLite: {peso_tflite_imagen:.6f} g")

# Crear imagen de resultado.

resultado_imagen = redimensionada.copy()

cv2.putText(
    resultado_imagen,
    f"Area: {area:.0f} cm2",
    (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (0, 0, 255),
    2,
    cv2.LINE_AA
)

cv2.putText(
    resultado_imagen,
    f"Peso estimado: {peso_tflite_imagen:.3f} g",
    (20, 85),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.9,
    (0, 0, 255),
    2,
    cv2.LINE_AA
)

cv2.putText(
    resultado_imagen,
    "Area ingresada manualmente",
    (20, 130),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.65,
    (255, 255, 255),
    2,
    cv2.LINE_AA
)

ruta_resultado = (
    CARPETA_IMAGENES / "resultado.jpg"
)

guardar_imagen(
    ruta_resultado,
    resultado_imagen
)


# ==================================================
# 8. COMPARAR KERAS Y TFLITE
# ==================================================

print("\n===== COMPARACION DE MODELOS =====")

print(
    "Area (cm2) | "
    "Keras (g) | "
    "TFLite (g) | "
    "Diferencia (g)"
)

ruta_csv = (
    CARPETA_TAREA / "comparacion_modelos.csv"
)

filas = []

for area_prueba in AREAS_PRUEBA:

    peso_keras = predecir_keras(
        area_prueba
    )

    peso_tflite = predecir_tflite(
        area_prueba
    )

    diferencia = abs(
        peso_keras - peso_tflite
    )

    filas.append([
        area_prueba,
        peso_keras,
        peso_tflite,
        diferencia
    ])

    print(
        f"{area_prueba:10} | "
        f"{peso_keras:9.5f} | "
        f"{peso_tflite:10.5f} | "
        f"{diferencia:.8f}"
    )

# Guardar resultados de inferencia.

with open(
    ruta_csv,
    "w",
    newline="",
    encoding="utf-8-sig"
) as archivo:

    escritor = csv.writer(archivo)

    escritor.writerow([
        "Area_cm2",
        "Peso_Keras_g",
        "Peso_TFLite_g",
        "Diferencia_g"
    ])

    escritor.writerows(filas)


# ==================================================
# 9. COMPARAR TAMANOS DE LOS MODELOS
# ==================================================

print("\n===== COMPARACION DE TAMANOS =====")

tam_keras = os.path.getsize(
    MODELO_KERAS
)

tam_tflite = os.path.getsize(
    MODELO_TFLITE
)

variacion = (
    (tam_tflite - tam_keras) / tam_keras
) * 100

reduccion = (
    (tam_keras - tam_tflite) / tam_keras
) * 100

print("Modelo Keras:", tam_keras, "bytes")
print("Modelo TFLite:", tam_tflite, "bytes")
print(f"Variacion: {variacion:.2f}%")
print(f"Reduccion de tamano: {reduccion:.2f}%")

ruta_csv_tamanos = (
    CARPETA_TAREA / "comparacion_tamanos.csv"
)

with open(
    ruta_csv_tamanos,
    "w",
    newline="",
    encoding="utf-8-sig"
) as archivo:

    escritor = csv.writer(archivo)

    escritor.writerow([
        "Modelo",
        "Tamano_bytes",
        "Tamano_KB"
    ])

    escritor.writerow([
        "Keras",
        tam_keras,
        tam_keras / 1024
    ])

    escritor.writerow([
        "TFLite",
        tam_tflite,
        tam_tflite / 1024
    ])

    escritor.writerow([
        "Reduccion_porcentual",
        reduccion,
        ""
    ])


# ==================================================
# 10. GUARDAR RESUMEN DE RESULTADOS
# ==================================================

ruta_resumen = (
    CARPETA_TAREA / "resumen_modelos.txt"
)

with open(
    ruta_resumen,
    "w",
    encoding="utf-8"
) as archivo:

    archivo.write(
        "ECOSORT AI - RESULTADOS TAREA 03 / HT-04\n\n"
    )

    archivo.write(
        "PROCESAMIENTO OPENCV\n"
    )

    archivo.write(
        f"Imagen utilizada: {ruta_original.name}\n"
    )

    archivo.write(
        f"Dimensiones originales: {imagen.shape}\n"
    )

    archivo.write(
        f"Dimensiones redimensionadas: {redimensionada.shape}\n"
    )

    archivo.write(
        "Escala de grises: aplicada\n"
    )

    archivo.write(
        "Umbral de Otsu: aplicado\n\n"
    )

    archivo.write(
        "ESTIMACION DE PESO\n"
    )

    archivo.write(
        f"Area ingresada: {area:.2f} cm2\n"
    )

    archivo.write(
        f"Peso Keras: {peso_keras_imagen:.8f} g\n"
    )

    archivo.write(
        f"Peso TFLite: {peso_tflite_imagen:.8f} g\n\n"
    )

    archivo.write(
        "COMPARACION DE MODELOS\n"
    )

    for fila in filas:

        archivo.write(
            f"{fila[0]} cm2 | "
            f"Keras: {fila[1]:.8f} g | "
            f"TFLite: {fila[2]:.8f} g | "
            f"Diferencia: {fila[3]:.10f} g\n"
        )

    archivo.write("\nCOMPARACION DE TAMANOS\n")

    archivo.write(
        f"Keras: {tam_keras} bytes\n"
    )

    archivo.write(
        f"TFLite: {tam_tflite} bytes\n"
    )

    archivo.write(
        f"Variacion: {variacion:.4f}%\n"
    )

    archivo.write(
        f"Reduccion: {reduccion:.4f}%\n"
    )

    archivo.write(
        "\nNOTA SOBRE EL MODELO\n"
    )

    archivo.write(
        "El modelo Keras utilizado fue reconstruido "
        "matematicamente a partir de predicciones del "
        "modelo TFLite para obtener equivalencia funcional. "
        "No representa un nuevo entrenamiento con el "
        "conjunto original de datos.\n"
    )

    archivo.write(
        "\nALCANCE\n"
    )

    archivo.write(
        "El area del papel se ingreso manualmente. "
        "OpenCV procesa la imagen, pero no detecta "
        "automaticamente el area ni el peso fisico.\n"
    )


# ==================================================
# 11. RESUMEN FINAL
# ==================================================

print("\n==========================================")
print("             PROCESO TERMINADO")
print("==========================================")

print(f"Area ingresada: {area:.2f} cm2")

print(
    f"Peso estimado: {peso_tflite_imagen:.6f} g"
)

print("\nARCHIVOS GENERADOS:")

print("Imagen original:", ruta_guardado_original)
print("Imagen redimensionada:", ruta_redimensionada)
print("Imagen gris:", ruta_gris)
print("Imagen binaria:", ruta_binaria)
print("Imagen resultado:", ruta_resultado)

print("Comparacion de inferencias:", ruta_csv)
print("Comparacion de tamanos:", ruta_csv_tamanos)
print("Resumen:", ruta_resumen)

print("\nOpenCV y TensorFlow Lite ejecutados correctamente.")
print("El area se ingreso manualmente.")
