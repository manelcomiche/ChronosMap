# 📸 Organizador de Medios (AI)

Una herramienta avanzada de organización de medios impulsada por IA, diseñada para agrupar fotos y vídeos de viajes multi-dispositivo en clusters significativos basados en la ubicación.

Esta herramienta fue desarrollada específicamente para manejar grandes cantidades de medios de diferentes dispositivos (Pixels, Samsungs, iPhones, GoPros) y fusionarlos en una estructura unificada, cronológica y consciente de la ubicación.

## 🔋 Filosofía de Diseño: Eficiencia y Bajo Coste

Este código ha sido diseñado con un enfoque primordial en la **eficiencia de recursos** y el **menor coste computacional posible**.

> [!NOTE]
> Aunque existen aproximaciones más sofisticadas (como modelos geoespaciales dedicados o modelos de IA de reconocimiento visual masivo), este proyecto prioriza un equilibrio óptimo entre precisión y ligereza, permitiendo su ejecución en hardware convencional sin requerir infraestructuras de computación pesadas.

## ✨ Características Principales

- 🧠 **Agrupación Impulsada por IA**: Utiliza **CLIP de OpenAI (ViT-B-32)** para "ver" tus fotos y agruparlas por similitud visual, incluso si no tienen datos GPS.
- 🕒 **División de Sesiones Temporales**: Detecta automáticamente brechas en tu línea de tiempo para separar diferentes actividades o días.
- 🔄 **Fusión Cross-Session**: Suficientemente inteligente para reconocer que fotos tomadas en el mismo lugar en diferentes momentos pertenecen a la misma ubicación.
- 📱 **Soporte Multi-Dispositivo**: Mapea convenciones de nombres específicas de dispositivos (Pixel `PXL_...`, Samsung `YYYYMMDD_...`) a identificadores limpios y unificados.
- 📊 **Informes Detallados**: Genera informes CSV completos que incluyen:
  - Detalle archivo por archivo.
  - Resúmenes de grupos.
  - Análisis de cobertura (qué dispositivos se usaron en cada lugar).
- 📂 **Exportación Centrada en Dispositivos**: Organiza los archivos en carpetas por dispositivo mientras mantiene nombres de archivo basados en la ubicación para facilitar la comparación entre diferentes cámaras.

## 🚀 Comenzando

### Requisitos Previos

Necesitarás Python 3.8+ y las siguientes dependencias:

```bash
pip install pillow exifread numpy pandas scikit-learn tqdm
pip install torch open_clip_torch   # Para agrupación visual por IA
pip install pillow-heif             # Para soporte HEIC (opcional)
```

### Instalación

1. Clona el repositorio:
   ```bash
   git clone https://github.com/tu-usuario/organizador-medios.git
   cd organizador-medios
   ```
2. Coloca tus medios en carpetas que coincidan con el `DEVICE_MAP` en el script (ej. `S25/`, `Pixel 10 XL Pro/`).

### Uso

Ejecuta el script con la configuración predeterminada:
```bash
python organizer.py
```

Opciones avanzadas:
```bash
# Vista previa sin copiar archivos
python organizer.py --no-copy

# Ajustar la rigurosidad de la similitud visual (menor = más estricto)
python organizer.py --merge-threshold 0.10

# Borrar caché y volver a procesar todas las imágenes a través de la IA
python organizer.py --clear-cache
```

## 🛠️ Configuración

Puedes personalizar el mapeo de dispositivos y las etiquetas de escena directamente en el script:

- **`DEVICE_MAP`**: Vincula los nombres de las carpetas con códigos cortos de dispositivos (ej. `"S25": "S25"`).
- **`SCENE_LABELS_ES`**: Las etiquetas en español utilizadas para nombrar las carpetas/archivos generados basándose en el reconocimiento de la IA.

## 📂 Estructura de Salida

La herramienta crea un directorio `Organizado/` con la siguiente estructura:

```text
Organizado/
├── GP10/
│   ├── 01_playa_GP10_001.jpg
│   ├── 01_playa_GP10_002.jpg
│   └── 02_selva_GP10_001.jpg
├── S25/
│   ├── 01_playa_S25_001.jpg
│   └── 03_rio_S25_001.mp4
└── detalle_archivos.csv
```

## 📜 Licencia

Licencia MIT - ¡siéntete libre de usarla y modificarla para tus propios viajes!
