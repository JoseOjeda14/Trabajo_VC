# Detector de cuerpo entero (1 o 2 jugadores)

Usa `../P4/yolo11n-pose.pt`. Necesita `ultralytics` y `opencv-python`.

    python detector_cuerpo.py                      # cámara 0, dos jugadores
    python detector_cuerpo.py --jugadores 1        # un solo jugador
    python detector_cuerpo.py --fuente 1           # otra cámara (o un vídeo)
    python detector_cuerpo.py --imgsz 640          # más preciso, más lento
    python test_detector_cuerpo.py                 # pruebas de la lógica

Teclas: **Q/ESC** salir, **R** reiniciar jugadores, **E** espejo.

## Usarlo desde vuestro código

```python
import cv2
from detector_cuerpo import DetectorCuerpo

detector = DetectorCuerpo(max_jugadores=2)
cap = cv2.VideoCapture(0)
ok, frame = cap.read()                    # sin voltear
for j in detector.procesar(frame):
    p = j.puntos["muneca_der"]
    if p.visible:
        print(j.id, p.xy)                 # píxeles de cv2.flip(frame, 1)
    print(j.cabeza.giro, j.cabeza.inclinacion, j.cabeza.direccion)
```

- Puntos: `cabeza`, `ingle`, `nariz` y, con `_izq` / `_der`, `ojo`, `oreja`,
  `hombro`, `codo`, `muneca`, `cadera`, `rodilla`, `pie`.
- Izquierda y derecha son las del jugador. Comprobad siempre `visible`.
- `pie` es el tobillo: el modelo no detecta la punta del pie.
- `giro`: grados aproximados; 0 de frente, positivo hacia la izquierda del
  jugador, 180 de espaldas, `None` si no se sabe.
- El jugador 1 es quien empieza a la izquierda de la pantalla. Si alguien
  desaparece más de 1,5 s, su número queda libre.

Ejecutadlo con el Python 3.11 del sistema (`python` en la terminal). En el
entorno conda `VC_P4` falla al cargar PyTorch (`OMP: Error #15`, está instalado dos veces).
