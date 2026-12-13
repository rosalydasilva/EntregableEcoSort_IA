
from pathlib import Path

import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify
from flask_cors import CORS


# =========================================
# CONFIGURACION DE ECOSORT AI
# =========================================

app = Flask(__name__)
CORS(app)

BASE_DIR = Path(__file__).resolve().parent

RUTA_MODELO = BASE_DIR / "Tarea01" / "peso_papel.keras"

AREA_MINIMA = 100.0
AREA_MAXIMA = 1000.0

NOMBRE_MODELO = "peso_papel.keras"


# =========================================
# CARGAR MODELO KERAS
# =========================================

if not RUTA_MODELO.is_file():
    raise FileNotFoundError(
        f"No se encontro el modelo: {RUTA_MODELO}"
    )

modelo = tf.keras.models.load_model(
    RUTA_MODELO,
    compile=False
)

print("====================================")
print("       ECOSORT AI - API PYTHON")
print("====================================")
print(f"Modelo cargado: {RUTA_MODELO}")
print("Estado: correcto")
print(f"Area permitida: {AREA_MINIMA} - {AREA_MAXIMA} cm2")
print("====================================")


# =========================================
# ESTADO DE LA API
# =========================================

@app.route("/api/estado", methods=["GET"])
def estado():

    return jsonify({
        "estado": "correcto",
        "aplicacion": "EcoSort AI",
        "modelo": NOMBRE_MODELO,
        "area_minima_cm2": AREA_MINIMA,
        "area_maxima_cm2": AREA_MAXIMA
    }), 200


# =========================================
# ESTIMACION DEL PESO DEL PAPEL
# =========================================

@app.route("/api/peso", methods=["POST"])
def estimar_peso():

    datos = request.get_json(silent=True)

    # Comprobar que se recibio un objeto JSON.

    if not isinstance(datos, dict):
        return jsonify({
            "error": "Debes enviar los datos en formato JSON."
        }), 400

    # Comprobar que exista el campo del area.

    if "area_cm2" not in datos:
        return jsonify({
            "error": "Debes proporcionar el area en cm2."
        }), 400

    valor_area = datos["area_cm2"]

    # No aceptar valores booleanos.

    if isinstance(valor_area, bool) or valor_area is None:
        return jsonify({
            "error": "Introduce un area numerica valida."
        }), 400

    try:
        area = float(valor_area)

    except (TypeError, ValueError, OverflowError):
        return jsonify({
            "error": "Introduce un area numerica valida."
        }), 400

    # Comprobar que el valor sea finito.

    if not np.isfinite(area):
        return jsonify({
            "error": "El area debe ser un numero finito."
        }), 400

    # Validar el intervalo solicitado por HT-04.

    if area < AREA_MINIMA or area > AREA_MAXIMA:
        return jsonify({
            "error": (
                f"El area debe estar entre "
                f"{AREA_MINIMA:.0f} y {AREA_MAXIMA:.0f} cm2."
            ),
            "area_ingresada": area,
            "area_minima_cm2": AREA_MINIMA,
            "area_maxima_cm2": AREA_MAXIMA
        }), 400

    try:

        # Preparar entrada para el modelo.

        entrada = np.array(
            [[area]],
            dtype=np.float32
        )

        # Ejecutar prediccion real con Keras.

        salida = modelo.predict(
            entrada,
            verbose=0
        )

        valores = np.asarray(salida).reshape(-1)

        if valores.size != 1:
            raise ValueError(
                "El modelo no devolvio una prediccion escalar."
            )

        prediccion = float(valores[0])

        if not np.isfinite(prediccion):
            raise ValueError(
                "El modelo produjo una prediccion no valida."
            )

        # Respuesta de la API.

        return jsonify({
            "estado": "correcto",
            "area_cm2": area,
            "peso_g": prediccion,
            "modelo": NOMBRE_MODELO,
            "unidad_area": "cm2",
            "unidad_peso": "g"
        }), 200

    except Exception:
        app.logger.exception(
            "Error durante la estimacion del peso."
        )

        return jsonify({
            "error": "No se pudo ejecutar la prediccion del modelo."
        }), 500


# =========================================
# INICIAR SERVIDOR
# =========================================

if __name__ == "__main__":

    print("\nEcoSort AI API iniciada.")
    print("Direccion: http://127.0.0.1:5000")
    print("Estado: http://127.0.0.1:5000/api/estado")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        use_reloader=False
    )
