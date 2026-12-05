# NLP & Generative AI Lab · Lenguaje natural e IA generativa

**Cuatro sistemas de IA sobre texto, construidos y evaluados en local con una GPU de 4 GB**: clasificación de
sentimiento y discurso de odio con Transformers, generación de música y de imágenes a partir de texto, y un
asistente conversacional con un LLM local conectado a Telegram.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8%20%C2%B7%20CUDA%2012.8-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-transformers%20%C2%B7%20diffusers-FFD21E?logo=huggingface&logoColor=black)
![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5--0.5B-000000)
![Telegram](https://img.shields.io/badge/Telegram-python--telegram--bot%2022-26A5E4?logo=telegram&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-m%C3%A9tricas-F7931E?logo=scikitlearn&logoColor=white)

> **English summary.** Four hands-on NLP and generative-AI experiments run locally on a 4 GB laptop GPU:
> (1) Spanish sentiment and hate-speech classification with RoBERTuito, evaluated with macro-F1, confusion
> matrices, error analysis and minimal-pair behavioural tests; (2) text-to-music with MusicGen, studying the
> effect of prompt vs. random seed; (3) text-to-image with SD-Turbo, measuring sampling steps and spatial
> prompt adherence with a predefined rubric; (4) a local LLM assistant (Qwen2.5 via Ollama) with bounded
> conversation memory, unit-tested helpers, controlled experiments on instructions, context and temperature,
> and an async Telegram bot with per-chat history and an ID allowlist. Every result below comes from my own
> runs. A 78-page study guide explaining the theory behind each model is included in [`docs/`](docs/).

---

## Índice

- [Qué hay en este repositorio](#qué-hay-en-este-repositorio)
- [Resultados destacados](#resultados-destacados)
- [1 · Sentimiento y odio con RoBERTuito](#1--sentimiento-y-odio-con-robertuito)
- [2 · Texto a música con MusicGen](#2--texto-a-música-con-musicgen)
- [3 · Texto a imagen con SD-Turbo](#3--texto-a-imagen-con-sd-turbo)
- [4 · Asistente con Ollama y Telegram](#4--asistente-con-ollama-y-telegram)
- [Retos de ingeniería resueltos](#retos-de-ingeniería-resueltos)
- [Cómo reproducirlo](#cómo-reproducirlo)
- [Estructura](#estructura)
- [Créditos y licencias](#créditos-y-licencias)

## Qué hay en este repositorio

```mermaid
flowchart LR
    T["Texto<br/>(mensaje, descripción o pregunta)"] --> A1["1 · ENTENDER<br/>RoBERTuito · encoder<br/>→ clase y scores"]
    T --> A2["2 · GENERAR AUDIO<br/>MusicGen · T5 + decoder + EnCodec<br/>→ onda de 32 kHz"]
    T --> A3["3 · GENERAR IMAGEN<br/>SD-Turbo · CLIP + U-Net + VAE<br/>→ imagen 512×512"]
    T --> A4["4 · CONVERSAR<br/>Qwen2.5 en Ollama + Telegram<br/>→ texto token a token"]
```

| Notebook | Tarea | Modelo | Qué se evalúa |
|---|---|---|---|
| [`01_sentimiento_y_odio`](notebooks/01_sentimiento_y_odio.ipynb) | Clasificación multiclase y multietiqueta | `pysentimiento/robertuito-*` (≈109 M) | Macro F1, matriz de confusión, análisis de errores, pares mínimos |
| [`02_text2melody_musicgen`](notebooks/02_text2melody_musicgen.ipynb) | Texto → música | `facebook/musicgen-small` | Efecto del prompt frente a la semilla, escucha con tabla |
| [`03_text2image_sd_turbo`](notebooks/03_text2image_sd_turbo.ipynb) | Texto → imagen | `stabilityai/sd-turbo` (float16) | Pasos de difusión, relación espacial, rúbrica 0/1 |
| [`04_asistente_ollama_telegram`](notebooks/04_asistente_ollama_telegram.ipynb) | Asistente conversacional | `qwen2.5:0.5b-instruct` (Q4_K_M) | Instrucciones, memoria, temperatura, bot de Telegram |
| [`docs/guia_de_estudio.pdf`](docs/guia_de_estudio.pdf) | Guía de 78 páginas | — | Teoría de cada modelo, figuras, código explicado y autoevaluación |

> 💡 GitHub no reproduce los audios incrustados en los notebooks. Los cuatro clips están en
> [`assets/audio/`](assets/audio/); también puedes abrir el notebook 2 en
> [nbviewer](https://nbviewer.org/) para escucharlos dentro del notebook.

## Resultados destacados

- **Macro F1 = 0,767 (validation) y 0,751 (test)** clasificando sentimiento en tweets en español, sin
  reentrenar nada, con la configuración fijada antes de mirar test.
- **Pares mínimos**: la misma frase con «políticos» o con «inmigrantes» recibe un sentimiento idéntico
  (0,9102), pero el score de odio pasa de **0,43 a 0,97**. El sentimiento mide la polaridad; el modelo de
  odio, la hostilidad hacia un colectivo.
- **Sesgo léxico documentado**: 26 de 28 mensajes negativos no son agresivos, y los dos únicos con scores
  altos son **falsos positivos** («Quien me ha llamado fea»).
- **MusicGen**: la *shape* `(1, 161920)` se explica con el *delay pattern*: 256 pasos − 3 = 253 frames × 640
  muestras = 5,06 s a 32 kHz.
- **SD-Turbo**: la semilla fija la composición y los pasos solo cambian el acabado. El modelo pierde la
  esfera azul y «tiñe» el cubo (*attribute binding*).
- **LLM local**: el historial gestionado por la aplicación hace que el bot recuerde una preferencia
  corregida («Rust»). Sin él, no puede saberlo. También se documenta una alucinación ante un dato que el
  modelo no tenía.

---

## 1 · Sentimiento y odio con RoBERTuito

Clasificación de tweets en NEG/NEU/POS (softmax) y de odio, agresividad y destinatario (HS, AG y TR, con
sigmoid independiente por etiqueta) con dos modelos RoBERTuito preentrenados con más de 500 M de tweets.

**Qué implementé:** `clasificar_sentimiento` (softmax por fila + `id2label`), `evaluar_sentimiento`
(macro F1 con scikit-learn y tabla de errores), seis pares mínimos con la hipótesis anotada **antes** de la
inferencia y `clasificar_odio` (sigmoid por etiqueta, columnas asignadas según `id2label`).

<p align="center"><img src="assets/figures/confusion.png" width="88%" alt="Matrices de confusión"></p>

- Casi todos los errores implican a la clase neutra, que es la frontera entre las otras dos. Errores
  NEG↔POS: solo 2 por partición.
- **Un score alto no garantiza acierto**: hay errores con más de un 90 % de confianza.

<p align="center"><img src="assets/figures/scores_errores.png" width="85%" alt="Scores de los errores"></p>

**Pares mínimos** (negación, emoji y destinatario):

<p align="center"><img src="assets/figures/pares_sentimiento.png" width="85%" alt="Pares de sentimiento"></p>
<p align="center"><img src="assets/figures/pares_odio.png" width="85%" alt="Pares de odio"></p>

**¿Es agresivo todo lo negativo?** Con los 28 tweets negativos reales de validation:

<p align="center"><img src="assets/figures/neg_vs_ag.png" width="80%" alt="Sentimiento frente a agresividad"></p>

## 2 · Texto a música con MusicGen

Generación de 5 s de audio con dos prompts que **solo** difieren en el instrumento («piano» o «acoustic
guitar»), cada uno con las semillas 22 y 47 (`guidance_scale=3.0`, `max_new_tokens=256`).

<p align="center"><img src="assets/figures/espectrogramas_musicgen.png" width="90%" alt="Espectrogramas"></p>

- El cambio de instrumento se cumple en las dos semillas. Con la misma semilla no se obtiene «la misma
  melodía con otro instrumento»: la generación autorregresiva diverge desde el primer código.
- Los espectrogramas confirman lo escuchado: el piano muestra armónicos limpios, mientras que la guitarra
  con semilla 22 tiene una ráfaga de ruido de banda ancha (~0,6–1 s), el «roce» anotado en la escucha.
- Audios: [`piano_seed22`](assets/audio/piano_seed22.wav) · [`guitarra_seed22`](assets/audio/guitarra_seed22.wav) ·
  [`piano_seed47`](assets/audio/piano_seed47.wav) · [`guitarra_seed47`](assets/audio/guitarra_seed47.wav)

<p align="center"><img src="assets/figures/delay_pattern.png" width="85%" alt="Delay pattern"></p>

## 3 · Texto a imagen con SD-Turbo

Prompt: *«A red cube to the left of a blue sphere on a plain white table, studio photo»*, con 1, 2 y 4
pasos, y la versión con la relación invertida (*right*) con 2 pasos. Semilla 22, `guidance_scale=0.0` y
float16 para que el modelo quepa en 4 GB de VRAM.

<p align="center"><img src="assets/images/panel_pasos_y_relacion.png" width="62%" alt="Panel de imágenes generadas"></p>
<p align="center"><img src="assets/figures/eval_imagenes.png" width="50%" alt="Rúbrica de evaluación"></p>

- Rúbrica definida **antes** de generar (objetos, colores y relación espacial; 1/0 por criterio).
- Más pasos no cambian la composición (la fija el ruido inicial) y con 4 aparece grano.
- Fallo de **vinculación de atributos**: la esfera desaparece y su azul acaba en la cara superior del cubo.
  Es un resultado negativo bien documentado: no se «retocó» el prompt hasta acertar.

## 4 · Asistente con Ollama y Telegram

LLM local (`qwen2.5:0.5b-instruct`, 494 M parámetros, cuantizado a 4 bits, 397 MB) servido por Ollama y
consultado con un cliente asíncrono.

**Qué implementé:**
- `construir_mensajes` (función pura: *system* + ventana de los 3 últimos turnos + pregunta) y
  `registrar_turno` (recorta por pares completos e ignora las respuestas vacías), con **pruebas basadas
  en `assert`**.
- `comparar_ollama`: experimentos controlados (una variable cada vez) sobre la instrucción, un dato no
  proporcionado, la memoria con y sin historial y la temperatura 0,2 frente a 0,8.
- Conexión con **Telegram**: historial independiente por chat (`context.chat_data`), comando `/reset`,
  lista de IDs permitidos, token leído con `getpass` o desde una variable de entorno y nunca impreso.

<p align="center"><img src="assets/figures/tokens_generados.png" width="80%" alt="Tokens generados"></p>

<p align="center"><img src="assets/images/telegram_demo.png" width="34%" alt="Demostración en Telegram"></p>

Pregunta → seguimiento que depende del contexto → `/reset` → el mismo seguimiento ya sin contexto. El
modelo no tiene memoria propia: solo «recuerda» lo que la aplicación le vuelve a enviar.

---

## Retos de ingeniería resueltos

Parte del valor del proyecto está en los problemas reales que hubo que diagnosticar:

| Problema | Causa | Solución |
|---|---|---|
| `No matching distribution for torch==2.8.0` | Instalación en el entorno `base`, con otra versión de Python (no había rueda `cp311`) | Entorno Conda aislado con Python 3.11 y verificación del intérprete |
| Descargas que fallarían en Windows | Ruta de 278 caracteres (límite de 260) por la caché de Hugging Face | `LongPathsEnabled` y caché redirigida con `HF_HOME` |
| Columna de referencia entera a `NaN` | Etiquetas `'0'` (texto) frente a claves `0` (entero): un error **silencioso** | Normalización de formatos + `assert` que falla en voz alta |
| Confundir agresividad con destinatario | El orden de salidas del modelo (`hateful, targeted, aggressive`) no era el del enunciado | Asignar columnas leyendo `id2label`, nunca por posición |
| SD-Turbo no cabe en 4 GB | ≈1,29 B parámetros: 5,2 GB en float32 | float16 (`variant="fp16"`, 2,6 GB) + `attention_slicing` |
| Celdas que fallan al reejecutarse | `del modelo` ejecutado dos veces | Celdas idempotentes (`globals().pop(nombre, None)`) |
| Diagnosticar el bot sin filtrar secretos | El error de arranque podía contener el token | *Traceback* con el token sustituido por `<TOKEN>` |

## Cómo reproducirlo

Requisitos: Windows o Linux, Python 3.11, GPU NVIDIA recomendada (probado con una RTX 3050 Ti Laptop de
4 GB; las actividades 1 y 4 funcionan en CPU) y [Ollama](https://ollama.com/download) para la actividad 4.

```bash
conda create -n UNIE_Texto python=3.11 pip
conda activate UNIE_Texto
# PyTorch (elige UNA variante)
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
# python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m ipykernel install --user --name UNIE_Texto --display-name "Python (UNIE_Texto)"

ollama pull qwen2.5:0.5b-instruct   # solo para la actividad 4
```

Los notebooks descargan los datos y los pesos la primera vez en `data/` (excluida del repositorio). Para
el bot, crea uno con [@BotFather](https://t.me/BotFather), exporta `TELEGRAM_BOT_TOKEN` o introdúcelo
cuando se pida, y añade tu ID (`/mi_id`) a `IDS_PERMITIDOS`.

| Entorno de los resultados | |
|---|---|
| Python | 3.11.18 |
| PyTorch | 2.8.0+cu128 |
| Librerías | transformers 4.49.0 · datasets 3.6.0 · pysentimiento 0.7.3 · diffusers 0.35.2 · ollama 0.6.4 · python-telegram-bot 22.8 |
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop (4 GB) |

## Estructura

```
├── notebooks/                       # los 4 notebooks con código, salidas y conclusiones
├── docs/guia_de_estudio.pdf         # guía de 78 páginas: teoría, figuras y autoevaluación
├── assets/
│   ├── figures/                     # gráficos generados a partir de los resultados
│   ├── images/                      # imágenes de SD-Turbo y captura de Telegram
│   └── audio/                       # los 4 clips de MusicGen (WAV, 32 kHz)
├── requirements.txt
└── environment.yml
```

## Créditos y licencias

- Proyecto realizado para la asignatura **Inteligencia Artificial** (Grado en Ingeniería Informática,
  curso 2026/27), práctica «Proyecto de texto» del profesor **Luis Felipe Gómez Gómez**. El enunciado, la
  carga de datos y modelos y las funciones marcadas como *proporcionadas* en los notebooks son material
  base de la asignatura. El resto (funciones de trabajo, experimentos, análisis, figuras y guía de estudio)
  lo desarrollé durante la práctica con apoyo de un asistente de IA (Claude).
- Modelos y datos de terceros, cada uno con su licencia: RoBERTuito / pysentimiento, el corpus
  `cardiffnlp/tweet_sentiment_multilingual`, MusicGen (pesos CC BY-NC 4.0), SD-Turbo (licencia de Stability
  AI, uso no comercial) y Qwen2.5 (Apache 2.0). Este repositorio no redistribuye ningún peso.
- Mi código se publica con licencia [MIT](LICENSE).

**Autor:** Daniel Serrano Martin ([Serdan1](https://github.com/Serdan1)) · Estudiante de Ingeniería Informática
