# Diario de Reuniones — PoseClash

**Asignatura:** Visión por Computador  
**Proyecto:** PoseClash (Combate 1vs1 en tiempo real controlado por visión por computador)  
**Equipo:** José Miguel Ojeda Hernández, Yenedey Morán Delgado y Mencey Montesdeoca Álamo

---

## 📋 Índice de sesiones

| Nº | Fecha | Tema principal | Estado |
| :-: | :--- | :--- | :-: |
| 01 | 26/12/2026 | Arranque del proyecto, primera reunión | Completada |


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
* **Plan de desarrollo:** Empezar por un corte vertical mínimo (puente binario Python–Godot) antes de integrar MediaPipe `PoseLandmarker 3D`, el clasificador ML en Scikit-learn y los modelos `.glb`.

---

