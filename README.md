# Esquiva la Silueta

Videojuego arcade interactivo en tiempo real controlado con tu propio cuerpo frente a la cámara web mediante **MediaPipe Selfie Segmentation**, **OpenCV**, **NumPy** y **Pygame (`pygame-ce`)**.

Tu silueta segmentada aparece en pantalla con estética neón futurista y debes moverte físicamente (inclinarte, desplazarte, agacharte) para esquivar obstáculos durante **5 minutos** y sobrevivir hasta el final.

---

## Requisitos del Sistema

- **Python 3.10+** (probado en **Python 3.14**)
- Cámara web funcional (o usar el parámetro `--demo` para probar sin cámara física)
- Conexión a internet la primera vez únicamente si se requiere descargar el modelo `.tflite` (ya incluido/auto-descargable en `models/selfie_segmenter_landscape.tflite`)

---

## Instalación y Configuración

El proyecto incluye soporte para entorno virtual `.venv` y dependencias fijadas en `requirements.txt` (usando `pygame-ce`, que expone exactamente el módulo `pygame` con soporte nativo para Python 3.14).

```bash
# 1. Crear entorno virtual (si aún no existe)
python3 -m venv .venv

# 2. Activar el entorno virtual
source .venv/bin/activate   # En Linux / macOS
# .venv\Scripts\activate    # En Windows

# 3. Instalar dependencias
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Cómo Ejecutar el Juego

### Modo Normal (con Cámara Web)
```bash
.venv/bin/python main.py
```

Si tienes varias cámaras conectadas, puedes seleccionar otra con `--camera`:
```bash
.venv/bin/python main.py --camera 1
```

### Modo Demo (sin Cámara Web)
Para probar todas las mecánicas (incluidos el gesto de **dos manos juntas** y el escudo elástico) sin webcam física:
```bash
.venv/bin/python main.py --demo
```
En modo `--demo`, mueve el cuerpo con **flechas / WASD**, agáchate con **`C`** o **`Flecha Abajo`**, mueve tus manos virtuales con el **ratón** y mantén **clic izquierdo** o **`F`** para **juntar ambas manos**.

### Opciones Adicionales
- `--windowed` : Inicia en modo ventana redimensionable en lugar de pantalla completa nativa (por defecto inicia en pantalla completa).
- `--difficulty {classic,challenge}` : Preset inicial de dificultad (`classic` = **Clásico / Normal** por defecto; `challenge` = **Desafío / Mejorado** con las mecánicas avanzadas configurables).
- `--scale 1.0` : Factor de escala de la silueta neón (por defecto `1.0`, silueta completa inmersiva).
- `--duration 60` : Cambia la duración de la partida en segundos (por defecto `300.0`, equivalente a 5:00 minutos, escalando proporcionalmente las 4 fases).
- `--width 1280 --height 720` : Ajusta la resolución virtual del lienzo de juego (16:9 HD, escalado y centrado proporcionalmente en cualquier monitor).

---

## Controles

| Tecla / Acción | Función |
| :--- | :--- |
| `ESPACIO` / `ENTER` | Iniciar partida desde el menú (o reiniciar en pantalla final) |
| `A` / `O` | Abrir el panel de **Ajustes / Configuración** (desde menú principal o pausa) |
| `F11` | Alternar entre pantalla completa nativa y modo ventana |
| `P` | Pausar / Reanudar la partida |
| `R` | Reiniciar partida rápidamente (en pausa o fin de juego) |
| `V` | Volver al menú principal (en pausa o fin de juego) |
| `B` | Alternar fondo entre cámara atenuada y fondo oscuro futurista |
| `N` | Alternar modo fondo **negro puro** (contraste máximo de silueta) |
| `M` | Silenciar / Activar audio (música de fondo y efectos de sonido) |
| `D` o `F3` | Mostrar/ocultar vista de diagnóstico (FPS reales de cámara/MediaPipe + FPS de renderizado, máscara y estado del núcleo) (`F3` en `--demo`) |
| `ESC` | Pausar durante partida; volver desde Ajustes; salir desde menú, pausa o pantalla final |

---

## Panel de Ajustes y Modos de Dificultad

Desde el menú principal o el menú de pausa (`[A]`, `[O]` o clic en **Ajustes**), el jugador puede elegir un modo predefinido o personalizar cada mecánica individualmente:

- **Clásico / Normal (`[1]`):** Experiencia base estable de `He-Dogde`: meteoritos simples sin fragmentación, obstáculos progresivos por fase, orbes dorados/verdes y Núcleo Vital contenido dentro de la silueta.
- **Desafío / Mejorado (`[2]`):** Activa las mecánicas avanzadas integradas de `He-Dogde-main-main`:
  - **Meteoritos Explosivos (`45%`):** Detonan a mitad de pantalla liberando `5–7` fragmentos que infligen `0.5` corazón de daño (con medios corazones visibles en el HUD).
  - **Meteoritos Dobles (Fases 2–4):** Probabilidad creciente (`10%`, `18%`, `28%`) de caída simultánea en dos carriles.
  - **Rayos Laterales / `SideBolt` (Fases 2–4):** Proyectiles horizontales rápidos con aviso de `1.1s` (simples en Fase 2 y hasta dobles izquierda+derecha en Fases 3–4).
  - **Orbes Especiales:** **Escudo Azul** (`7.0s` de burbuja protectora que destruye meteoritos/fragmentos al contacto) y **Arcoíris** (`+2` vidas o `+800` puntos con vidas al máximo).
  - **Velocidad, Tasa (`1.35×`) y Aceleración por Fase (`1.05×`–`1.35×`)** ajustables de forma independiente.
  - **Alcance Libre del Núcleo:** Permite extender el núcleo siguiendo el brazo aunque salga del contorno de la silueta.
- **Ambientación Sonora y Volumen:** Activa o desactiva la música (`music/enigmatic_encounter.mp3` con respaldo procedural en 4 fases) y ajusta de forma independiente el volumen de **Música** y **Efectos (SFX)**.

---

## Mecánicas y Curva de 5 Minutos

- **Núcleo Vital en el Pecho (Estilo Bullet-Hell):** La silueta neón completa se dibuja mediante **MediaPipe Selfie Segmentation** (`256×144` en frames alternos con escalado `INTER_LINEAR` al lienzo `1280×720`), mientras **MediaPipe Pose** (`PoseLandmarker Lite` a `320×180` en **todos** los frames) detecta ambos hombros para situar un **Núcleo Vital** (radio `22 px`) en el centro del pecho (`mid_y + 15%`). Solo los impactos sobre ese núcleo quitan vidas, permitiendo esquivas milimétricas incluso cerca de la cámara.
- **Sistema de Respaldo en 3 Niveles con Lerp Adaptativo:**
  1. **Pose + Suavizado Adaptativo (`0.30 – 0.85`):** Suave (`0.30`) cuando estás quieto para evitar temblor, y ultrarrápido (`0.85`) al esquivar bruscamente para que el núcleo nunca se quede atrás.
  2. **Centroide de Máscara:** Si `Pose` pierde los hombros, el núcleo sigue suavemente el centro de masa superior-central de la silueta segmentada.
  3. **Memoria:** Si sales del encuadre o se tapa la cámara, el núcleo permanece en su última posición válida con el aviso `"BUSCANDO SEÑAL..."` sin detener el juego.
- **Vidas e Invulnerabilidad:** Empiezas con **5 vidas** y obtienes **1.5 segundos de escudo/invulnerabilidad** (parpadeo blanco/rojo en el núcleo) tras recibir un golpe.
- **Extremidades Reforzadas:** La máscara de `Selfie Segmentation` aplica dilatación ligera, suavizado gaussiano y borde neón en `256×144` antes de escalarse a `1280×720`, reforzada con un trazo neón esquelético de **MediaPipe Pose** sobre hombros, codos, muñecas, caderas, rodillas y tobillos.
- **Gesto de "Dos Manos Juntas" (`MediaPipe Pose`):** Detecta ambas manos (`LEFT_WRIST`, `RIGHT_WRIST`, `LEFT_INDEX`, `RIGHT_INDEX`) sin sobrecargar la CPU con otro modelo. Al acercar ambas manos (con histéresis espacial y temporal anti-parpadeo) aparece un anillo brillante en el punto medio:
  - **Mecánica A · Atracción Magnética de Orbes:** Junta las dos manos dentro de `150 px` de un orbe para engancharlo con un haz de energía y llévalo hacia tu corazón (`+250 pts` o `+1/+2 Vidas` / `Escudo`). Si separas las manos antes, el orbe se suelta.
  - **Mecánica B · Escudo Elástico del Núcleo Vital:** Junta las dos manos sobre tu corazón para arrastrarlo como escudo (respetando la opción **"Corazón restringido a silueta"** de Ajustes); al separarlas regresa elásticamente al centro del pecho.
- **Orbes Recolectables:**
  - **Orbes Dorados:** `+250` puntos extra al tocarlos o llevarlos a tu núcleo (`46 px` de radio de absorción).
  - **Orbes Verdes:** Recuperan `+1 vida` (o `+400` puntos si ya tienes el máximo).
  - **Orbes Escudo Azul / Arcoíris** *(modo Desafío o activables en Ajustes)*: El **Escudo Azul** otorga `7.0s` de escudo activo contra meteoritos y fragmentos; el **Arcoíris** recupera `+2 vidas` (o `+800` pts).

### Fases de Dificultad
1. **Minuto 0:00 – 1:00 (`FASE 1 · CALENTAMIENTO`):** Meteoritos desde arriba (en modo Desafío, `45%` son explosivos y liberan fragmentos de `0.5` corazón de daño).
2. **Minuto 1:00 – 2:30 (`FASE 2 · LÁSERES`):** Se suman rayos láser horizontales/verticales con **1.5s de advertencia** (en modo Desafío, también meteoritos dobles `10%` y rayos laterales `SideBolt`).
3. **Minuto 2:30 – 4:00 (`FASE 3 · HOLE IN THE WALL`):** Barreras con **zona segura verde** (*¡Agáchate!*, *¡A la izquierda!*, *¡A la derecha!*, etc.) con cuenta regresiva visual (en modo Desafío, más meteoritos dobles `18%` y `SideBolt` hasta dobles).
4. **Minuto 4:00 – 5:00 (`FASE 4 · CLÍMAX FINAL`):** Combinación rápida de meteoritos, láseres y zonas seguras hasta completar los **05:00** (Victoria); en modo Desafío, velocidad máxima, `28%` dobles y ráfagas laterales frecuentes.

---

## Estructura del Proyecto

- `main.py` — Punto de entrada, argumentos CLI (`--difficulty`, `--demo`, etc.) y ciclo de vida de recursos.
- `config.py` — Constantes de resolución, umbrales de máscara, paleta neón, `GameSettings` (presets Clásico/Desafío) y definición de fases.
- `segmentation.py` — Hilo de captura de webcam con ajuste 16:9 sin deformación, espejo horizontal (`cv2.flip`), inferencia escalonada (**Pose** en `320×180` cada frame + **Selfie Segmentation** en `256×144` en frames alternos), Lerp adaptativo (`0.30–0.85`), gesto de **dos manos juntas** con histéresis, respaldo en 3 niveles y escalado limpio a `1280×720`.
- `obstacles.py` — Obstáculos (`Meteor`, `MeteorShard`, `Laser`, `SideBolt`, `SafeZoneWall`), coleccionables (`Orb`: puntos, vida, escudo y arcoíris) con colisión precisa contra el Núcleo Vital y efectos (`Particle`, `FloatingText`).
- `game.py` — Máquina de estados (`MENU`, `SETTINGS`, `PLAYING`, `PAUSED`, `GAME_OVER`, `VICTORY`), panel interactivo de Ajustes, lienzo virtual `1280×720` escalado centrado en pantalla completa, director de fases, colisiones al núcleo, HUD con medios corazones y panel de diagnóstico dual (`CAM/MP FPS` + `RENDER FPS`).
- `audio.py` — Gestor de música de fondo (`music/enigmatic_encounter.mp3` con pausa/reanudación/fade y respaldo procedural en 4 fases) + sintetizador de efectos arcade con `numpy` y `pygame.mixer`.
- `music/` — Pistas musicales de ambientación para las partidas (`enigmatic_encounter.mp3`).
- `requirements.txt` — Versiones exactas de dependencias.

---

## Solución de Problemas

- **No detecta bien mi silueta:** Aléjate un poco de la cámara para mostrar torso y hombros dentro del marco de calibración, evita contraluz fuerte detrás de ti y asegúrate de tener iluminación frontal uniforme.
- **Sin cámara web física o permiso denegado:** Usa `.venv/bin/python main.py --demo` para probar el juego completo sin webcam.
- **Error de audio en entornos sin tarjeta de sonido:** El módulo `audio.py` detecta automáticamente la falta de dispositivo de audio y continúa en modo silencioso sin cerrar el juego.
