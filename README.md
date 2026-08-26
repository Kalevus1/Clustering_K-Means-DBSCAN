# 🧭 Clustering Studio

Autor: **KALEVI LATVA AIJO ALEGRIA** · Windows · 100 % local (nada sale de tu equipo)

Un mismo motor de **agrupamiento (clustering)** —los algoritmos **K-means** y **DBSCAN**—
puesto a trabajar en **tres usos reales**, elegibles desde pestañas. Nació como una demo
educativa y evolucionó a un **sistema completo**.

## 🗂️ Las 3 pestañas

| Pestaña | Qué hace | Para qué sirve |
|---------|----------|----------------|
| 🎨 **Paleta de colores** | Subes una imagen → K-means agrupa sus píxeles → colores dominantes con **HEX** | Diseño, presentaciones, decoración |
| 📊 **Segmentar mis datos** | Pegas/subes un **CSV** de 2 columnas → agrupa con K-means o DBSCAN → puedes **exportar** el CSV con la columna de grupo | Segmentar clientes, productos, alumnos, encuestas |
| 📚 **Aprende cómo funciona** | Demo interactiva paso a paso (dataset tipo Iris) con iteraciones, zoom y ε/minPts | Entender de verdad K-means y DBSCAN |

## 📦 Dos versiones

| Versión | Archivo | Cómo se usa |
|---------|---------|-------------|
| 🖥️ **Escritorio (.exe)** | `ClusteringStudio.exe` (Release) | Doble clic, sin instalar nada |
| 🐍 **Python** | `clustering_studio.py` | `ClusteringStudio.bat` |
| 🌐 **Web (HTML)** | `web/index.html` | Doble clic → navegador. Ideal para **GitHub Pages** |

> La web y el escritorio comparten **el mismo motor** (K-means++ y DBSCAN) y las 3 pestañas.

## ⬇️ Descargar (sin instalar Python)

En **[Releases](../../releases)**: `ClusteringStudio_carpeta.zip` → descomprime y ejecuta
**`ClusteringStudio.exe`**.
*(Es un `.exe` sin firmar: Windows SmartScreen puede pedir "Más info → Ejecutar de todos modos".)*

## ▶️ Cómo usar cada modo

**🎨 Paleta:** *Elegir imagen* (o arrastrar en la web) → mueve el slider **k** para pedir más o
menos colores → clic en un color para **copiar su HEX**.

**📊 Mis datos:** *Cargar ejemplo* para ver cómo funciona, o pega tu CSV y *Leer datos* → elige
las columnas **X** e **Y** y el método → **Agrupar**. Con *Descargar CSV con grupos* te llevas
tus filas etiquetadas.
- **K-means**: tú decides cuántos grupos (**k**).
- **DBSCAN**: agrupa por densidad y marca como **ruido** los puntos aislados (ajusta **ε** y **minPts**).

**📚 Aprende:** cambia el total de puntos, **k** y la **iteración** para ver moverse los centroides;
a la derecha, **ε** y **minPts** cambian la sensibilidad de DBSCAN. Rueda = zoom · arrastrar =
desplazar · doble clic = reset (en la versión web).

## ⚙️ Tecnología

- **Python 3.12** · **PySide6** (Qt 6) · **NumPy** (motor) · **Pillow** (leer imágenes).
- Gráficos dibujados con `QPainter` (sin dependencias extra de graficado).
- Web: HTML + Canvas, un solo archivo, sin librerías externas.
- Reutiliza el entorno `..\.venv_face`; si no, `instalar.bat` crea `.venv`.

## 🔨 Generar el `.exe`

`pip install pyinstaller` y doble clic en **`crear_exe.bat`** → queda en `dist\ClusteringStudio\`.

---

Desarrollado y documentado por **KALEVI LATVA AIJO ALEGRIA**.
