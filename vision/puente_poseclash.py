import socket
import struct
import sys
import threading
import time
from pathlib import Path
import cv2

#Importamos el detector
RUTA_DETECTOR = Path(__file__).resolve().parent / "Detector" / "TrabajoFinal"
sys.path.insert(0, str(RUTA_DETECTOR))
from detector_cuerpo import DetectorCuerpo, Camara, NOMBRES

UDP_IP = "127.0.0.1"
UDP_PORT = 4242
TCP_PORT = 4243

# Orden exacto de los 19 puntos que leerá Godot (17 COCO + cabeza + ingle)
PUNTOS_RED = NOMBRES + ("cabeza", "ingle")


class ServidorVideoTCP:
    """Envía el último frame JPEG por TCP sin bloquear el tracking."""

    def __init__(self, host="127.0.0.1", port=TCP_PORT):
        self.cond = threading.Condition()
        self.ultimo_jpg = None
        self.seq = 0
        self.activo = True
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind((host, port))
        self.srv.listen(1)
        self.srv.settimeout(1.0)
        threading.Thread(target=self._bucle, daemon=True).start()

    def actualizar(self, jpg_bytes: bytes):
        with self.cond:
            self.ultimo_jpg = jpg_bytes
            self.seq += 1
            self.cond.notify_all()

    def _bucle(self):
        while self.activo:
            try:
                conn, _ = self.srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            print("Godot conectado al canal de vídeo TCP.")
            with conn:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                enviado = -1
                while self.activo:
                    with self.cond:
                        self.cond.wait_for(
                            lambda: self.seq != enviado or not self.activo, timeout=1.0
                        )
                        if not self.activo:
                            break
                        if self.seq == enviado or self.ultimo_jpg is None:
                            continue
                        datos = self.ultimo_jpg
                        enviado = self.seq
                    try:
                        conn.sendall(struct.pack("<I", len(datos)) + datos)
                    except OSError:
                        print("Godot desconectado del vídeo TCP (esperando reconexión)...")
                        break

    def cerrar(self):
        self.activo = False
        with self.cond:
            self.cond.notify_all()
        try:
            self.srv.close()
        except OSError:
            pass


def empaquetar_jugadores(jugadores, ancho: int, alto: int) -> bytes:
    """Empaqueta J1 y J2 en 368 bytes fijos (184 bytes por jugador)."""
    por_id = {j.id: j for j in jugadores}
    partes = []
    for jid in (1, 2):
        j = por_id.get(jid)
        if j is None:
            partes.append(struct.pack("<Bfff", 0, 0.0, 0.0, 0.0))
            partes.append(b"\x00" * (len(PUNTOS_RED) * 9))
            continue

        giro = j.cabeza.giro if j.cabeza.giro is not None else 0.0
        incl = j.cabeza.inclinacion if j.cabeza.inclinacion is not None else 0.0
        escala = (j.caja[3] - j.caja[1]) / max(alto, 1)
        partes.append(struct.pack("<Bfff", 1, giro, incl, escala))

        for nombre in PUNTOS_RED:
            p = j.puntos[nombre]
            partes.append(struct.pack("<ffB", p.x / ancho, p.y / alto, 1 if p.visible else 0))

    return b"".join(partes)


def main():
    detector = DetectorCuerpo(max_jugadores=2, imgsz=480, espejo=True)
    camara = Camara(0)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    video_srv = ServidorVideoTCP()

    print(f"Puente PoseClash activo | UDP:{UDP_PORT} | Video TCP:{TCP_PORT} (Ctrl+C para parar)")
    frames, t_fps = 0, time.perf_counter()

    try:
        while True:
            frame, t = camara.leer()
            if frame is None:
                break

            alto, ancho = frame.shape[:2]
            jugadores = detector.procesar(frame, t)

            # 1. Enviar tracking binario por UDP
            paquete = empaquetar_jugadores(jugadores, ancho, alto)
            udp.sendto(paquete, (UDP_IP, UDP_PORT))

            # 2. Voltear en espejo, reducir a 640x360 y enviar JPEG por TCP
            vista = cv2.flip(frame, 1)
            peque = cv2.resize(vista, (640, 360), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", peque, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok:
                video_srv.actualizar(buf.tobytes())

            frames += 1
            ahora = time.perf_counter()
            if ahora - t_fps >= 2.0:
                print(f"{frames / (ahora - t_fps):.1f} FPS | Jugadores detectados: {[j.id for j in jugadores]}")
                frames, t_fps = 0, ahora
    except KeyboardInterrupt:
        print("Puente detenido.")
    finally:
        video_srv.cerrar()
        udp.close()
        camara.cerrar()


if __name__ == "__main__":
    main()
