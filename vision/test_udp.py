import socket
import struct
import time
import math

UDP_IP = "127.0.0.1"
UDP_PORT = 4242

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
print(f"Enviando datos binarios a {UDP_IP}:{UDP_PORT}... (Ctrl+C para parar)")

t = 0.0
try:
    while True:
        x = math.cos(t) * 2.0
        y = math.sin(t) * 1.5
        paquete = struct.pack("<ff", x, y)
        sock.sendto(paquete, (UDP_IP, UDP_PORT))
        t += 0.08
        time.sleep(1 / 30)
except KeyboardInterrupt:
    print("Emisor detenido.")
finally:
    sock.close()
