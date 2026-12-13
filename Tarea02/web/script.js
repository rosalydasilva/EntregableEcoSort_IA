
const URL_MODELO = "./modelo/";
const URL_API = "http://127.0.0.1:5000";

const DB_NAME = "EcoSortAI";
const DB_VERSION = 2;
const STORE_NAME = "historial";

const UMBRAL_CONFIANZA = 70;
const AREA_MINIMA = 100;
const AREA_MAXIMA = 1000;

let modelo = null;
let archivoActual = null;
let prediccionesActuales = [];
let cargando = false;
let urlVistaPrevia = null;

const $ = (id) => document.getElementById(id);

const entradaImagen = $("imagen");
const imagenVista = $("imagenVista");
const mensajeImagen = $("mensajeImagen");
const botonClasificar = $("clasificarBtn");
const resultado = $("resultado");

// ======================================
// BASE DE DATOS E HISTORIAL
// ======================================

function abrirDB() {
  return new Promise((resolve, reject) => {

    if (!("indexedDB" in window)) {
      return reject(
        new Error("Este navegador no permite IndexedDB.")
      );
    }

    const request = indexedDB.open(
      DB_NAME,
      DB_VERSION
    );

    request.onupgradeneeded = (event) => {
      const db = event.target.result;

      if (!db.objectStoreNames.contains(STORE_NAME)) {
        const store = db.createObjectStore(
          STORE_NAME,
          {
            keyPath: "id",
            autoIncrement: true
          }
        );

        store.createIndex(
          "fecha",
          "fecha",
          { unique: false }
        );
      }
    };

    request.onsuccess = () => {
      resolve(request.result);
    };

    request.onerror = () => {
      reject(request.error);
    };

    request.onblocked = () => {
      reject(
        new Error("La base de datos está bloqueada por otra pestaña.")
      );
    };
  });
}

async function guardarPrueba(datos) {
  const db = await abrirDB();

  return new Promise((resolve, reject) => {

    const tx = db.transaction(
      STORE_NAME,
      "readwrite"
    );

    tx.objectStore(STORE_NAME).add(datos);

    tx.oncomplete = () => {
      db.close();
      resolve(true);
    };

    tx.onerror = () => {
      db.close();
      reject(tx.error);
    };

    tx.onabort = () => {
      db.close();

      reject(
        tx.error ||
        new Error("No se pudo guardar la prueba.")
      );
    };
  });
}

async function obtenerPruebas() {
  const db = await abrirDB();

  return new Promise((resolve, reject) => {

    const tx = db.transaction(
      STORE_NAME,
      "readonly"
    );

    const req = tx.objectStore(STORE_NAME).getAll();

    req.onsuccess = () => {

      const rows = req.result || [];

      db.close();

      resolve(
        rows.sort(
          (a, b) =>
            new Date(b.fecha) - new Date(a.fecha)
        )
      );
    };

    req.onerror = () => {
      db.close();
      reject(req.error);
    };
  });
}

// ======================================
// FUNCIONES AUXILIARES
// ======================================

function escapar(texto) {
  return String(texto ?? "").replace(
    /[&<>"']/g,
    c => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;"
    }[c])
  );
}

function normalizarClase(nombre) {
  return String(nombre || "")
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/\s+/g, "");
}

// Determinar si la predicción es confiable.

function resultadoDePrueba(prueba) {

  const confianza = Number(
    prueba?.confianza ?? 0
  );

  if (
    !Number.isFinite(confianza) ||
    confianza < UMBRAL_CONFIANZA
  ) {
    return "Resultado incierto";
  }

  return prueba?.material || "Sin identificar";
}

function validarArea(area) {
  return (
    Number.isFinite(area) &&
    area >= AREA_MINIMA &&
    area <= AREA_MAXIMA
  );
}

// ======================================
// MOSTRAR HISTORIAL
// ======================================

async function mostrarHistorial() {

  const contenedor = $("listaHistorial");

  try {

    const pruebas = await obtenerPruebas();

    $("totalPruebas").textContent =
      pruebas.length;

    // Contar únicamente clasificaciones confiables.

    $("totalPapel").textContent =
      pruebas.filter(p =>
        resultadoDePrueba(p) !== "Resultado incierto" &&
        normalizarClase(p.material) === "papel"
      ).length;

    $("totalPlastico").textContent =
      pruebas.filter(p =>
        resultadoDePrueba(p) !== "Resultado incierto" &&
        normalizarClase(p.material) === "plastico"
      ).length;

    $("totalCarton").textContent =
      pruebas.filter(p =>
        resultadoDePrueba(p) !== "Resultado incierto" &&
        normalizarClase(p.material) === "carton"
      ).length;

    if (!pruebas.length) {

      contenedor.innerHTML =
        '<div class="empty">Todavía no hay pruebas guardadas.</div>';

      return;
    }

    contenedor.innerHTML = pruebas.map(p => {

      const src = p.imagen instanceof Blob
        ? URL.createObjectURL(p.imagen)
        : "";

      const fecha = p.fecha
        ? new Date(p.fecha).toLocaleString("es-PE")
        : "Fecha no disponible";

      const confianza = Number(p.confianza || 0);

      const etiqueta = resultadoDePrueba(p);

      const detalleIncierto =
        etiqueta === "Resultado incierto"
          ? `
            <small>
              Clase más probable:
              ${escapar(p.material || "Sin identificar")}
            </small>
          `
          : "";

      return `
        <article class="history-item">

          ${
            src
              ? `<img src="${src}" alt="Residuo clasificado">`
              : '<div class="empty">IMG</div>'
          }

          <div>

            <b>${escapar(etiqueta)}</b>

            ${detalleIncierto}

            <small>
              ${escapar(p.nombre || "Imagen")} ·
              ${escapar(fecha)}
            </small>

          </div>

          <span class="confidence">
            ${
              Number.isFinite(confianza)
                ? confianza.toFixed(2)
                : "0.00"
            }%
          </span>

        </article>
      `;
    }).join("");

  } catch (error) {

    contenedor.innerHTML = `
      <div class="empty">
        No se pudo leer el historial:
        ${escapar(error.message)}
      </div>
    `;
  }
}

// ======================================
// CARGAR MODELO DE CLASIFICACIÓN
// ======================================

async function cargarModelo() {

  try {

    if (!window.tmImage) {
      throw new Error(
        "No se cargó la biblioteca de Teachable Machine. Revisa tu conexión a Internet."
      );
    }

    modelo = await tmImage.load(
      URL_MODELO + "model.json",
      URL_MODELO + "metadata.json"
    );

    resultado.textContent =
      "Modelo de clasificación cargado. Selecciona una imagen.";

  } catch (error) {

    modelo = null;

    resultado.textContent =
      "No se pudo cargar el modelo. Verifica la carpeta modelo y los archivos JSON y pesos. " +
      error.message;
  }
}

// ======================================
// SELECCIONAR IMAGEN
// ======================================

entradaImagen.addEventListener("change", () => {

  const archivo =
    entradaImagen.files &&
    entradaImagen.files[0];

  if (!archivo) return;

  if (!archivo.type.startsWith("image/")) {

    resultado.textContent =
      "Selecciona un archivo de imagen válido.";

    entradaImagen.value = "";

    return;
  }

  // Liberar la vista previa anterior.

  if (urlVistaPrevia) {
    URL.revokeObjectURL(urlVistaPrevia);
  }

  archivoActual = archivo;

  urlVistaPrevia = URL.createObjectURL(archivo);

  imagenVista.src = urlVistaPrevia;

  imagenVista.style.display = "block";

  mensajeImagen.style.display = "none";

  botonClasificar.disabled = !modelo;

  resultado.textContent =
    "Imagen lista. Presiona «Analizar imagen».";
});

// ======================================
// CLASIFICAR RESIDUO
// ======================================

botonClasificar.addEventListener(
  "click",
  async () => {

    if (!archivoActual || !modelo || cargando) {

      if (!modelo) {

        resultado.textContent =
          "El modelo todavía no está disponible. Comprueba la carpeta modelo y recarga la página.";
      }

      return;
    }

    cargando = true;

    botonClasificar.disabled = true;

    botonClasificar.textContent = "Analizando...";

    try {

      const predicciones =
        await modelo.predict(imagenVista);

      if (
        !Array.isArray(predicciones) ||
        predicciones.length === 0
      ) {
        throw new Error(
          "El modelo no devolvió predicciones."
        );
      }

      predicciones.sort(
        (a, b) =>
          b.probability - a.probability
      );

      prediccionesActuales = predicciones;

      const mejor = predicciones[0];

      const confianza =
        Number(mejor.probability) * 100;

      if (
        !Number.isFinite(confianza) ||
        confianza < 0 ||
        confianza > 100
      ) {
        throw new Error(
          "El modelo devolvió una confianza no válida."
        );
      }

      // Aplicar el umbral del 70 %.

      const estado =
        confianza < UMBRAL_CONFIANZA
          ? "Resultado incierto"
          : mejor.className;

      const detalles = predicciones.map(p =>
        `${p.className}: ${
          (Number(p.probability) * 100).toFixed(2)
        }%`
      ).join("\n");

      // Mostrar el resultado.

      resultado.innerHTML = `

        <span class="prediction">
          ${escapar(estado)}
        </span>

        <span class="confidence">
          Confianza: ${confianza.toFixed(2)}%
        </span>

        ${
          confianza < UMBRAL_CONFIANZA
            ? `
              <p>
                La clase más probable es:
                ${escapar(mejor.className)}.
              </p>
            `
            : ""
        }

        <br><br>

        ${escapar(detalles).replace(/\n/g, "<br>")}

      `;

      // Guardar la clase predicha y el estado mostrado
      // por separado para conservar la información real.

      await guardarPrueba({

        nombre: archivoActual.name,

        material: mejor.className,

        resultado: estado,

        confianza,

        predicciones: predicciones.map(p => ({
          clase: p.className,
          confianza:
            Number(p.probability) * 100
        })),

        imagen: archivoActual,

        fecha: new Date().toISOString()
      });

      await mostrarHistorial();

      resultado.innerHTML +=
        '<br><span class="confidence">✓ Prueba guardada correctamente.</span>';

    } catch (error) {

      resultado.textContent =
        "Error al clasificar o guardar la prueba: " +
        error.message;

    } finally {

      cargando = false;

      botonClasificar.disabled =
        !archivoActual || !modelo;

      botonClasificar.textContent =
        "Analizar imagen →";
    }
  }
);

// ======================================
// ESTIMACIÓN DEL PESO CON API KERAS
// ======================================

$("estimarBtn").addEventListener(
  "click",
  async () => {

    const campoArea = $("areaPapel");

    const area = Number(campoArea.value);

    const salida = $("resultadoPeso");

    const boton = $("estimarBtn");

    // Validar el intervalo de HT-04.

    if (!validarArea(area)) {

      salida.innerHTML = `

        <span class="weight-icon">⚠</span>

        <small>VALOR NO VÁLIDO</small>

        <strong>—</strong>

        <p>
          El área debe estar entre
          ${AREA_MINIMA} y ${AREA_MAXIMA} cm².
        </p>

      `;

      return;
    }

    boton.disabled = true;

    boton.textContent = "Calculando...";

    try {

      const respuesta = await fetch(
        `${URL_API}/api/peso`,
        {
          method: "POST",

          headers: {
            "Content-Type": "application/json"
          },

          body: JSON.stringify({
            area_cm2: area
          })
        }
      );

      const datos = await respuesta.json();

      if (!respuesta.ok) {

        throw new Error(
          datos.error ||
          "No se pudo calcular el peso."
        );
      }

      const peso = Number(datos.peso_g);

      if (!Number.isFinite(peso)) {
        throw new Error(
          "La API devolvió un peso no válido."
        );
      }

      salida.innerHTML = `

        <span class="weight-icon">⚖</span>

        <small>
          PREDICCIÓN DEL MODELO REAL
        </small>

        <strong>
          ${peso.toFixed(3)}
          <small>g</small>
        </strong>

        <p>
          Área ingresada:
          ${Number(datos.area_cm2).toLocaleString("es-PE")} cm²
        </p>

        <p>
          Modelo utilizado:
          ${escapar(datos.modelo)}
        </p>

      `;

    } catch (error) {

      salida.innerHTML = `

        <span class="weight-icon">⚠</span>

        <small>ERROR DE CONEXIÓN</small>

        <strong>—</strong>

        <p>${escapar(error.message)}</p>

        <p>
          Verifica que la API de Python esté funcionando.
        </p>

      `;

    } finally {

      boton.disabled = false;

      boton.innerHTML =
        'Calcular estimación <span>→</span>';
    }
  }
);

// ======================================
// ACTUALIZAR HISTORIAL
// ======================================

$("actualizarHistorial").addEventListener(
  "click",
  mostrarHistorial
);

// ======================================
// EXPORTAR HISTORIAL CSV
// ======================================

$("exportarCSV").addEventListener(
  "click",
  async () => {

    try {

      const pruebas = await obtenerPruebas();

      if (!pruebas.length) {

        alert(
          "Todavía no hay registros para exportar."
        );

        return;
      }

      const filas = [

        [
          "ID",
          "Imagen",
          "Resultado",
          "Clase predicha",
          "Confianza (%)",
          "Fecha"
        ]

      ];

      pruebas.forEach(p => {

        const confianza =
          Number(p.confianza ?? 0);

        filas.push([

          p.id ?? "",

          p.nombre ?? "",

          resultadoDePrueba(p),

          p.material ?? "",

          Number.isFinite(confianza)
            ? confianza.toFixed(2)
            : "0.00",

          p.fecha ?? ""

        ]);
      });

      const csv =
        "\uFEFF" +
        filas.map(f =>

          f.map(v =>
            `"${String(v).replace(/"/g, '""')}"`
          ).join(";")

        ).join("\r\n");

      const url = URL.createObjectURL(
        new Blob(
          [csv],
          {
            type: "text/csv;charset=utf-8;"
          }
        )
      );

      const a = document.createElement("a");

      a.href = url;

      a.download =
        "resultados_pruebas_ecosort.csv";

      document.body.appendChild(a);

      a.click();

      a.remove();

      setTimeout(() => {
        URL.revokeObjectURL(url);
      }, 1000);

    } catch (error) {

      alert(
        "No se pudo exportar el historial: " +
        error.message
      );
    }
  }
);

// ======================================
// INICIAR APLICACIÓN
// ======================================

window.addEventListener(
  "DOMContentLoaded",
  async () => {

    // Mostrar historial existente.
    await mostrarHistorial();

    // Cargar modelo de imágenes.
    await cargarModelo();

    // Activar botón cuando el modelo esté disponible.
    botonClasificar.disabled = !modelo;
  }
);
