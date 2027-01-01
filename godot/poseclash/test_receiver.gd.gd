extends CSGBox3D

const PORT := 4242
var udp := PacketPeerUDP.new()
var buffer := StreamPeerBuffer.new()

func _ready() -> void:
	buffer.big_endian = false
	var err := udp.bind(PORT)
	if err != OK:
		push_error("No se pudo abrir el puerto UDP %d (error %d)" % [PORT, err])
	else:
		print("Escuchando paquetes binarios en el puerto ", PORT)

func _process(_delta: float) -> void:
	var ultimo_paquete := PackedByteArray()
	while udp.get_available_packet_count() > 0:
		ultimo_paquete = udp.get_packet()

	if ultimo_paquete.size() == 8:
		buffer.data_array = ultimo_paquete
		buffer.seek(0)
		position.x = buffer.get_float()
		position.y = buffer.get_float()

func _exit_tree() -> void:
	udp.close()
