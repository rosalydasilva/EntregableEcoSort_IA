============================================================
                 ECOSORT AI - README
 Clasificación inteligente de residuos y estimación de peso
============================================================

PROYECTO: EcoSort AI
MÓDULO: PIAD-528 - Taller de Desarrollo de Aplicaciones con Machine Learning
CARRERA: Ingeniería de Software con Inteligencia Artificial
SEMESTRE: V
INSTITUCIÓN: SENATI - Escuela de Tecnologías de la Información

DATOS DEL ESTUDIANTE
--------------------
Apellidos y nombres: [COMPLETAR]
ID / bloque: [COMPLETAR]
Instructor: [COMPLETAR]
Centro de formación: [COMPLETAR]
Fecha de entrega: [CONFIRMAR CON EL INSTRUCTOR]

IMPORTANTE: Reemplazar los campos entre corchetes antes de entregar.
Agregar también los enlaces reales de Google Colab con permiso de lectura.
No inventar enlaces ni afirmar que se desplegó hardware físico si solo se
realizó la propuesta técnica.


1. DESCRIPCIÓN DEL PROYECTO
---------------------------
EcoSort AI es un proyecto académico que reúne preparación de datos,
regresión lineal con una red neuronal, clasificación de imágenes de residuos,
procesamiento de imágenes con OpenCV y ejecución local de un modelo mediante
TensorFlow Lite.

El clasificador de imágenes reconoce tres categorías:
- Papel
- Plástico
- Cartón

El componente de regresión recibe un área de papel expresada en centímetros
cuadrados (cm²) y estima su peso en gramos (g).

ALCANCE Y LIMITACIONES
- El conjunto de regresión contiene datos simulados para papel de gramaje
  supuesto de 80 g/m². No es una balanza certificada.
- El área del papel se introduce manualmente. OpenCV procesa la fotografía,
  pero este proyecto no calcula automáticamente las dimensiones ni el área.
- La confianza del clasificador es una puntuación del modelo, no una garantía
  de que la predicción sea correcta.
- La aplicación muestra “Resultado incierto” cuando la confianza es menor
  al 70 %.
- No se afirma un despliegue físico en Arduino o Raspberry Pi. El hardware se
  presenta como una propuesta de implementación en el borde.


2. ESTRUCTURA DEL PROYECTO
--------------------------
La carpeta raíz utilizada durante el desarrollo fue:
C:\Users\Alumno\Documents\EcoSort_AI

Estructura de referencia:

EcoSort_AI/
|
|-- api.py
|-- README.txt
|-- Informe_EcoSort.pdf
|-- Informe_EcoSort.docx
|-- Evidencias_Generales/
|
|-- Tarea01/
|   |-- Tarea01_EcoSort_AI.ipynb
|   |-- peso_papel.csv
|   |-- peso_papel.keras
|   |-- metricas_prueba.csv
|   |-- predicciones_prueba.csv
|   |-- historial_entrenamiento.csv
|   |-- resumen_entrenamiento.txt
|
|-- Tarea02/
|   |-- Entrenamiento/
|   |   |-- Papel/       (15 imágenes)
|   |   |-- Plasticos/   (15 imágenes)
|   |   `-- Carton/      (15 imágenes)
|   |-- Pruebas/
|   |   |-- Papel/       (5 imágenes)
|   |   |-- Plasticos/   (5 imágenes)
|   |   `-- Carton/      (5 imágenes)
|   |-- web/
|   |   |-- index.html
|   |   |-- styles.css
|   |   |-- script.js
|   |   |-- evaluacion.html (si se conserva el evaluador)
|   |   `-- modelo/
|   |       |-- model.json
|   |       |-- metadata.json
|   |       `-- weights.bin (o el archivo de pesos indicado por model.json)
|   |-- exportacion.ipynb
|   |-- peso_papel.keras
|   |-- peso_papel.h5
|   `-- resultados_pruebas_ecosort.csv
|
|-- Tarea03/
|   |-- Tarea03.py
|   |-- Tarea03_EcoSort_AI.ipynb
|   |-- peso_papel.keras
|   |-- peso_papel.tflite
|   |-- comparacion_modelos.csv
|   |-- comparacion_tamanos.csv
|   |-- resumen_modelos.txt
|   `-- imagenes/
|       |-- original.jpg
|       |-- redimensionada.jpg
|       |-- imagen_gris.jpg
|       |-- imagen_binaria.jpg
|       `-- resultado.jpg
|
`-- Tarea04/
    `-- Tarea04_EcoSort_AI.ipynb

La estructura anterior es una guía de organización basada en los archivos
vistos durante la revisión. Antes de comprimir, comprobar que cada ruta exista.
No incluir carpetas de respaldo de modelos en el ZIP de entrega, salvo que el
instructor solicite conservar el historial de versiones.


3. REQUISITOS DE SOFTWARE
-------------------------
Entorno local reportado durante las pruebas:
- Windows
- Python 3.11
- TensorFlow 2.21.0
- NumPy 2.4.6
- OpenCV 5.1.0
- Pandas 3.1.2 (instalación local reportada)
- Flask y Flask-CORS para la API
- TensorFlow.js y Teachable Machine Image para el clasificador web
- Visual Studio Code y Google Chrome

Las versiones pueden variar según el entorno de ejecución. En Google Colab
se registraron versiones distintas de algunas bibliotecas; documentar la
versión que aparezca en cada notebook ejecutado.

Instalación local de dependencias Python, desde PowerShell:

    python -m pip install numpy pandas matplotlib scikit-learn tensorflow opencv-python flask flask-cors

Comprobar instalaciones:

    python --version
    python -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"
    python -c "import cv2; print('OpenCV:', cv2.__version__)"
    python -c "import pandas as pd; print('Pandas:', pd.__version__)"
    python -c "import flask; print('Flask:', flask.__version__)"

Si una biblioteca no está instalada, instalarla con pip. No reinstalar
paquetes que ya funcionen sin una razón concreta.


4. TAREA 01 - PREPARACIÓN DE DATOS Y REGRESIÓN LINEAL
----------------------------------------------------
Notebook:
Tarea01/Tarea01_EcoSort_AI.ipynb

Dataset:
Tarea01/peso_papel.csv

Modelo Keras final:
Tarea01/peso_papel.keras

Procedimiento:
1. Se generó un dataset simulado de 40 registros.
2. El área se generó entre 100 y 1000 cm².
3. El peso de referencia se calculó como área × 0.008, con ruido
   gaussiano simulado de media 0 y desviación estándar 0.025.
4. Se comprobaron valores faltantes y duplicados.
5. Se utilizó una división 80/20 con random_state=42: 32 registros de
   entrenamiento y 8 de prueba.
6. Arquitectura: entrada de una variable, Rescaling(1./1000) y Dense(1).
7. Optimizador Adam; pérdida MSE.
8. Se ejecutaron dos etapas de entrenamiento: 200 épocas y luego 1000
   épocas adicionales tras recompilar el modelo.

Resultados de la última reejecución local informada:
- Pérdida final de la segunda etapa: 0.0004803109
- Pérdida de validación final: 0.0007063184
- MSE sobre las 8 filas de prueba: 0.00060071
- RMSE sobre las 8 filas de prueba: 0.02450947
- R² sobre las 8 filas de prueba: 0.99980575

Estos valores corresponden a la última reejecución local comunicada en
PowerShell. No sustituirlos por métricas de ejecuciones anteriores.
El archivo metricas_prueba.csv, si se encuentra, contiene el registro
numérico de dicha ejecución.

Para repetir el entrenamiento y exportar los modelos sincronizados se usó
un bloque de Python ejecutado desde PowerShell que leyó peso_papel.csv,
realizó la división de datos, entrenó el modelo y exportó Keras, H5 y TFLite.
El notebook debe conservarse como evidencia del procedimiento. Si sus salidas
almacenadas son de una ejecución anterior, volver a ejecutarlo o aclarar en
el informe cuál ejecución produjo las métricas finales.

Exportaciones:
- peso_papel.keras: formato nativo Keras.
- peso_papel.h5: formato HDF5 heredado.


5. TAREA 02 - CLASIFICACIÓN WEB DE RESIDUOS
-------------------------------------------
Carpeta web:
Tarea02/web/

Modelo de clasificación:
Tarea02/web/modelo/

Dataset de imágenes reportado:
- Entrenamiento: 15 imágenes por clase, 45 en total.
- Pruebas: 5 imágenes por clase, 15 en total.
- Clases: Papel, Plasticos y Carton.

La aplicación web utiliza el modelo exportado desde Teachable Machine en
formato TensorFlow.js. Los archivos de modelo incluyen model.json,
metadata.json y el archivo de pesos que referencia model.json.

Funciones implementadas:
- Selección de fotografías JPG, PNG o WEBP.
- Vista previa de la imagen.
- Predicción de Papel, Plástico o Cartón.
- Presentación de confianza y probabilidades por clase.
- Umbral de confianza del 70 %: debajo de ese valor se muestra
  “Resultado incierto”.
- Historial local mediante IndexedDB.
- Exportación del historial a CSV.
- Consulta de estimación de peso mediante la API Python.

Resultado de la evaluación automatizada de las 15 imágenes de prueba:
- Total evaluado: 15.
- Aciertos de clase: 14.
- Errores de clase: 1.
- Exactitud observada: 93.33 % (14/15 × 100).
- Resultados con confianza inferior al 70 % en esta evaluación: 0.

El error observado fue una imagen de la carpeta Carton clasificada como
Papel con 99.59 % de confianza. No ocultar este error en el informe.
La matriz de confusión, usando el orden Papel, Plástico y Cartón, es:

                 Predicho
Esperado       Papel  Plástico  Cartón
Papel             5       0        0
Plástico          0       5        0
Cartón            1       0        4

El CSV de evaluación contiene el nombre/ruta de imagen, clase esperada,
clase predicha, confianza, decisión y acierto. Conservarlo como evidencia.

Para ejecutar la web:
1. Abrir PowerShell.
2. Iniciar la API en una ventana independiente (ver sección 6).
3. Abrir otra ventana y ejecutar:

    cd C:\Users\Alumno\Documents\EcoSort_AI\Tarea02\web
    python -m http.server 8000

4. Abrir en Chrome:

    http://localhost:8000

No abrir index.html directamente con file://; utilizar localhost.

Para ejecutar la evaluación de las fotografías, abrir:

    http://localhost:8000/evaluacion.html

Seleccionar la carpeta Pruebas (con sus tres subcarpetas) y pulsar
“Evaluar las fotografías”. Descargar el CSV de evaluación. El resultado
reportado para el conjunto utilizado fue 14/15 = 93.33 %.


6. API PYTHON - ESTIMACIÓN DEL PESO
-----------------------------------
Archivo:
api.py

La API se desarrolló con Flask, Flask-CORS y TensorFlow. El endpoint de
predicción es POST /api/peso y recibe JSON con el campo area_cm2.
El intervalo permitido es de 100 a 1000 cm².

Iniciar la API desde la raíz del proyecto:

    cd C:\Users\Alumno\Documents\EcoSort_AI
    python api.py

Mantener esa ventana abierta mientras se usa la página web.

Endpoints:
- GET http://127.0.0.1:5000/api/estado
- POST http://127.0.0.1:5000/api/peso

Ejemplo de solicitud:

    Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/peso" -Method POST -ContentType "application/json" -Body '{"area_cm2":250}'

La respuesta observada después del último entrenamiento fue cercana a:
- area_cm2: 250
- peso_g: 2.0033085 g
- modelo: peso_papel.keras

La salida puede variar ligeramente si se vuelve a entrenar el modelo.
La API rechaza áreas fuera del intervalo permitido. Se comprobaron 50,
1100 y -10 cm², que devolvieron error HTTP 400.


7. TAREA 03 - VISIÓN ARTIFICIAL Y TENSORFLOW LITE
------------------------------------------------
Script:
Tarea03/Tarea03.py

Notebook:
Tarea03/Tarea03_EcoSort_AI.ipynb

Modelos:
- Tarea03/peso_papel.keras
- Tarea03/peso_papel.tflite

Imágenes generadas en Tarea03/imagenes/:
- original.jpg
- redimensionada.jpg
- imagen_gris.jpg
- imagen_binaria.jpg
- resultado.jpg

El script utiliza OpenCV para leer la fotografía, guardar el original,
redimensionar a 640 × 480, convertir a escala de grises y generar una imagen
binaria complementaria con umbral de Otsu.

El área se ingresa manualmente dentro del intervalo 100–1000 cm². Después,
el programa ejecuta el modelo Keras y el intérprete TensorFlow Lite, muestra
la estimación en gramos y escribe el resultado sobre la imagen.

Ejecutar:

    cd C:\Users\Alumno\Documents\EcoSort_AI\Tarea03
    python Tarea03.py

Cuando el programa solicite el área, introducir un valor entre 100 y 1000.
Por ejemplo: 250.

Resultados de la última ejecución informada tras el último entrenamiento:
- OpenCV: 5.1.0.
- TensorFlow: 2.21.0.
- NumPy: 2.4.6.
- Imagen original leída: 613 × 474 píxeles.
- Imagen redimensionada: 640 × 480 píxeles.
- Entrada TFLite: forma [1, 1], tipo float32.
- Salida TFLite: forma [1, 1], tipo float32.

Comparación de inferencias de la última ejecución:
Área (cm²) | Keras (g) | TFLite (g) | Diferencia (g)
200        | 1.60401   | 1.60401    | 0.00000012
500        | 3.99980   | 3.99980    | 0.00000048
900        | 7.19418   | 7.19418    | 0.00000000

Tamaños informados después del último entrenamiento:
- Keras: 18,107 bytes.
- TFLite: 1,116 bytes.
- Reducción de tamaño: 93.84 %.

El área es un dato manual. La imagen procesada no se utiliza para detectar
automáticamente el área ni para medir el peso físico del papel.


8. TAREA 04 / HT-04 - TINYML, EDGE Y FOG COMPUTING
--------------------------------------------------
Notebook localizado:
Tarea04/Tarea04_EcoSort_AI.ipynb

La tarea HT-04 complementa el procesamiento OpenCV y la inferencia TFLite.
La propuesta técnica contempla el flujo:

Cámara o ingreso manual de área
          |
          v
Procesamiento local con OpenCV
          |
          v
Modelo TensorFlow Lite
          |
          v
Estimación del peso y visualización

Conceptos para documentar:

TinyML:
Ejecución de modelos de aprendizaje automático en dispositivos de recursos
limitados, con restricciones de memoria, procesamiento y consumo energético.

Edge Computing:
Procesamiento cerca de la fuente de datos, por ejemplo, en una Raspberry Pi
que recibe una fotografía, procesa la imagen y ejecuta la inferencia local.

Fog Computing:
Capa intermedia entre dispositivos de borde y servicios centrales, que
puede coordinar varios equipos, almacenar resultados o distribuir tareas.

Propuesta de hardware:
- Arduino Nano 33 BLE Sense: dispositivo de bajo consumo para sensores y
  tareas TinyML sencillas, sujeto a la compatibilidad y tamaño del modelo.
- Raspberry Pi: alternativa con más recursos para cámara, OpenCV y ejecución
  de TensorFlow Lite.

No se declara una implementación física real si no se dispone de evidencia
de que el modelo fue ejecutado en dicho hardware. En ese caso se presenta
como propuesta de despliegue.

Antes de entregar, abrir Tarea04_EcoSort_AI.ipynb, ejecutarlo o comprobar
sus salidas y confirmar que incluya la explicación, esquema y evidencias
solicitadas por la ficha HT-04.


9. RESULTADOS Y LIMITACIONES
----------------------------
Resultados principales comprobados durante el desarrollo:
- API Flask responde correctamente y predice con el modelo Keras.
- La API valida el intervalo de área 100–1000 cm².
- La aplicación web carga el clasificador TensorFlow.js.
- El historial IndexedDB conserva las pruebas guardadas.
- El clasificador obtuvo 14 aciertos de 15 en el conjunto de prueba
  evaluado (93.33 %).
- OpenCV generó las imágenes original, redimensionada, gris, binaria y
  resultado.
- Keras y TFLite dieron resultados prácticamente equivalentes en las tres
  áreas de comparación de la última ejecución.
- El modelo TFLite tiene un tamaño menor que el archivo Keras en la versión
  comparada.

Limitaciones:
- El dataset de regresión es simulado y no representa una calibración
  experimental de una balanza.
- La evaluación del clasificador usa solo 15 imágenes; el porcentaje no
  garantiza el mismo desempeño con fotografías nuevas del mundo real.
- Se observó un error de clasificación en una imagen de Cartón.
- La confianza del modelo no equivale a una probabilidad calibrada de acierto.
- No se ha demostrado despliegue físico en hardware TinyML.
- La estimación del peso depende de que el usuario proporcione correctamente
  el área y del supuesto de gramaje usado en los datos simulados.


10. REPRODUCIBILIDAD Y ENTREGA
------------------------------
Orden recomendado para reproducir el proyecto:
1. Instalar las dependencias Python.
2. Revisar/ejecutar el notebook de Tarea01.
3. Verificar los archivos CSV y modelos de Tarea01.
4. Iniciar api.py.
5. Iniciar el servidor web local en Tarea02/web.
6. Abrir la aplicación en http://localhost:8000.
7. Ejecutar la evaluación de las 15 imágenes desde evaluacion.html, si está
   incluida en la carpeta web.
8. Ejecutar Tarea03.py para procesar la fotografía y comparar Keras/TFLite.
9. Abrir y comprobar el notebook de Tarea04.

Lista de verificación antes de crear el ZIP:
[ ] Completar datos del estudiante e instructor.
[ ] Añadir enlaces reales de Colab con permiso de lectura.
[ ] Comprobar que los notebooks se abran y tengan código/salidas pertinentes.
[ ] Confirmar las 45 imágenes de entrenamiento y 15 de prueba.
[ ] Incluir el CSV de evaluación de las 15 fotografías.
[ ] Incluir los modelos Keras, H5, TFLite y TF.js requeridos.
[ ] Incluir imágenes originales y procesadas de Tarea03.
[ ] Añadir capturas auténticas de las ejecuciones.
[ ] Revisar el informe PDF final.
[ ] Abrir el ZIP final para comprobar que los archivos estén incluidos.

Nombre sugerido del ZIP según la guía:
DASILVA_ROSALY_PIAD528.zip


11. DECLARACIÓN DE DATOS Y APOYO
--------------------------------
Los datos utilizados para entrenar la regresión fueron generados de forma
simulada y se identifican como tales. Las fotografías del clasificador se
organizaron en tres clases y se separaron en entrenamiento y prueba.
El desarrollo recibió apoyo de herramientas de IA; el estudiante debe
revisar el código, comprender el procedimiento y poder explicar las
operaciones, métricas, limitaciones y resultados presentados.

FIN DEL README
============================================================