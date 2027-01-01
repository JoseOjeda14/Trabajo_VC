# Diario de Reuniones — PoseClash

**Asignatura:** Visión por Computador  
**Proyecto:** PoseClash (Combate 1vs1 en tiempo real controlado por visión por computador)  
**Equipo:** José Miguel Ojeda Hernández, Yenedey Morán Delgado y Mencey Montesdeoca Álamo

---

## 📋 Índice de sesiones

| Nº | Fecha | Tema principal | Estado |
| :-: | :--- | :--- | :-: |
| 01 | 26/12/2026 | Arranque del proyecto, primera reunión | Completada |
| 02 | 27/12/2026 | Búsqueda y selección de modelos 3D (`.glb`) | Completada |
| 03 | 28/12/2026 | Diseño e implementación base del detector corporal (`YOLO11-pose`) | Completada |
| 04 | 29/12/2026 | Persistencia de jugadores, filtro One-Euro, orientación de cabeza y tests | Completada |
| 05 | 30/12/2026 | Puesta a punto del entorno, proyecto en Godot 4 y prueba de puente binario UDP | Completada |
| 06 | 01/01/2027 | Integración completa del puente UDP/TCP con vídeo de fondo AR y validación | Completada |

---

## Reunión #01 — 26 de diciembre de 2026

* **Duración:** *40 minutos*
* **Modalidad:** *Online*

### Orden del día
1. Definición del alcance final del MVP y los extras opcionales de *PoseClash*.
2. Revisión del feedback docente sobre la comunicación entre Python y Godot.
3. Organización del repositorio compartido en GitHub y reparto inicial de tareas.

### Acuerdos y decisiones técnicas
* **Arquitectura de comunicación:** Se descarta el uso de JSON siguiendo la indicación del profesor.
* **Estructura del repositorio:** Se acuerda dividir el proyecto en `vision/`, `godot/`, `dataset/` y `docs/` para facilitar la reproducibilidad exigida en la entrega final.
* **Plan de desarrollo:** Empezar por un corte vertical mínimo (puente binario Python–Godot) antes de integrar el detector de pose, el clasificador ML en Scikit-learn y los modelos `.glb`.

---

## Reunión #02 — 27 de diciembre de 2026

* **Duración:** *50 minutos*
* **Modalidad:** *Online*

### Orden del día
1. Definir la estética visual de los accesorios y elementos de combate de *PoseClash*.
2. Búsqueda y recopilación de modelos 3D libres de derechos compatibles con Godot 4.
3. Revisión de requisitos técnicos de los assets (formato, peso y escala).

### Acuerdos y decisiones técnicas
* **Formato estándar:** Todos los modelos 3D se descargarán o exportarán en formato **`.glb` (glTF 2.0 binario)** para garantizar compatibilidad directa con Godot 4 y conservar materiales y texturas en un solo archivo.
* **Categorías de assets:** Se acuerda recopilar modelos ligeros (*low-poly*) para tres bloques: equipamiento visual sobre el cuerpo (cascos/máscaras para diferenciar J1 y J2), armas/escudos anclados a las manos y proyectiles o efectos de ataque.
* **Criterio de rendimiento:** Descartar mallas con exceso de polígonos o texturas pesadas para mantener la fluidez en tiempo real junto al procesado de vídeo en local.

---

## Reunión #03 — 28 de diciembre de 2026

* **Duración:** *1 hora 15 minutos*
* **Modalidad:** *Online / Trabajo paralelo*

### Orden del día
1. Evaluación práctica del rendimiento multipersona (1 y 2 jugadores en pantalla).
2. Implementación de la primera versión del módulo de detección corporal en `vision/Detector/`.
3. Definición de la interfaz de datos que devolverá el detector al resto del sistema.

### Acuerdos y decisiones técnicas
* **Cambio de MediaPipe a YOLO11-pose:** Tras evaluar la estabilidad en escenas con dos jugadores simultáneos, se decide utilizar **`YOLO11-pose` (`yolo11n-pose.pt`)** mediante `ultralytics` y `opencv-python`, ya que ofrece mejor consistencia multipersona y evita cruces de esqueletos en movimientos rápidos. MediaPipe queda descartado para cuerpo entero (solo se retomaría si hiciera falta detección fina de dedos).
* **Estructura del módulo (`detector_cuerpo.py`):** Se encapsula el detector en la clase `DetectorCuerpo` y las estructuras `Jugador`, `Punto` y `Cabeza`, exponiendo los 17 puntos clave COCO más dos puntos sintéticos calculados (`cabeza` e `ingle`) con bandera explícita de visibilidad (`visible`).
* **Lectura en hilo dedicado:** Se implementa una clase `Camara` con captura asíncrona en segundo plano para trabajar siempre con el último fotograma disponible y evitar acumulación de latencia.

---

## Reunión #04 — 29 de diciembre de 2026

* **Duración:** *1 hora 30 minutos*
* **Modalidad:** *Online / Trabajo paralelo*

### Orden del día
1. Resolver la estabilidad de identidades entre Jugador 1 y Jugador 2.
2. Reducir el temblor de las articulaciones detectadas y estimar la orientación de la cabeza.
3. Creación de pruebas automatizadas y documentación de uso del detector.

### Acuerdos y decisiones técnicas
* **Seguimiento persistente (`SeguidorJugadores`):** Se implementa asignación por predicción de velocidad y coste mínimo de distancia, asignando J1 al jugador situado a la izquierda en pantalla, filtrando personas lejanas del fondo por tamaño mínimo (`tam_min`) y manteniendo la plaza reservada durante `1,5 s` ante oclusiones breves.
* **Suavizado sin retardo (`FiltroOneEuro`):** Se añade un filtro One-Euro independiente por articulación y jugador para eliminar el ruido en reposo sin penalizar la respuesta en golpes o movimientos rápidos.
* **Orientación geométrica de la cabeza (`estimar_cabeza`):** Se calcula el ángulo de giro (*yaw*) y la inclinación lateral (*roll*) a partir de nariz, ojos y orejas, manteniendo el análisis sobre el fotograma sin voltear para que YOLO no confunda izquierda y derecha antes de aplicar el modo espejo.
* **Validación y documentación:** Se suben `test_detector_cuerpo.py` y el `README.md` del módulo en `vision/Detector/TrabajoFinal/`. También se documenta el conflicto `OMP: Error #15` en el entorno Conda `VC_P4`, confirmando la necesidad de usar Python 3.11 en un entorno virtual limpio.

---

## Reunión #05 — 30 de diciembre de 2026

* **Duración:** *1 hora*
* **Modalidad:** *Online*

### Orden del día
1. Unificación del entorno de desarrollo local en Python 3.11 y control de versiones.
2. Creación del proyecto base en Godot 4 dentro del repositorio.
3. Prueba de concepto del puente binario Python–Godot sin JSON.

### Acuerdos y decisiones técnicas
* **Entorno reproducible:** Se configura `.venv` con Python 3.11, se añade `.gitignore` (excluyendo `.venv/`, `.godot/` y cachés de Python) y se publica `requirements.txt` en la raíz del repositorio.
* **Proyecto Godot 4:** Se inicializa el proyecto `PoseClash` en `godot/poseclash/` con una escena de prueba 3D (`test_bridge.tscn`) compuesta por `Camera3D`, `DirectionalLight3D` y un cubo `CSGBox3D`.
* **Validación del protocolo binario UDP:** Se crea el emisor `vision/test_udp.py` (empaquetando coordenadas `(x, y)` con `struct.pack("<ff", x, y)`) y el receptor `test_receiver.gd` usando `PacketPeerUDP` y `StreamPeerBuffer` en el puerto `4242`. Se verifica el movimiento continuo del cubo en tiempo real sin usar JSON.

---

## Reunión #06 — 1 de enero de 2027

* **Duración:** *1 hora 20 minutos*
* **Modalidad:** *Online*

### Orden del día
1. Conectar `DetectorCuerpo` con Godot 4 mediante el puente binario definitivo.
2. Implementar el envío de vídeo de la webcam en tiempo real para el modo de realidad aumentada en Godot.
3. Pruebas integradas de detección y posicionamiento 3D en directo.

### Acuerdos y decisiones técnicas
* **Doble canal binario (`vision/puente_poseclash.py`):**
  * **Canal UDP (puerto `4242`):** Envía paquetes fijos de **368 bytes** (184 bytes por jugador) con estado activo, giro e inclinación de cabeza, escala del jugador y los 19 puntos normalizados `[0.0, 1.0]` con su bandera de visibilidad.
  * **Canal TCP (puerto `4243`):** Servidor en hilo independiente (`ServidorVideoTCP`) que transmite fotogramas en espejo reescalados a `640×360` en formato JPEG precedidos por una cabecera de 4 bytes con su longitud, permitiendo reconectar Godot sin reiniciar Python.
* **Escena AR en Godot (`pose_ar.tscn` y `pose_ar_receiver.gd`):** Se proyecta el flujo TCP sobre un plano de fondo 3D y se convierten las coordenadas normalizadas de pantalla a espacio 3D mediante `Camera3D.project_position()`, colocando marcadores de prueba (cubo con rotación en la cabeza y esferas en ambas muñecas, azul para J1 y rojo para J2).
* **Resultado de las pruebas:** Se establece `pose_ar.tscn` como escena principal, se incorpora `ultralytics` a `requirements.txt` y se valida el funcionamiento completo en directo (webcam fluida + seguimiento correcto de cabeza y muñecas).
* **Próximos pasos:** Diseñar el conjunto de poses de combate, grabar el dataset en `dataset/` para entrenar el clasificador en Scikit-learn y añadir el byte de `accion_id` al paquete UDP junto a las mecánicas de vida, proyectiles y modelos `.glb` en Godot.
