extends Node3D

const UDP_PORT := 4242
const TCP_PORT := 4243
const NUM_PUNTOS := 19
const BYTES_POR_JUGADOR := 184  # 13 cabecera + 19 * 9 puntos
const TAM_PAQUETE := BYTES_POR_JUGADOR * 2

# Índices clave dentro de los 19 puntos enviados por Python
const IDX_MUNECA_IZQ := 9
const IDX_MUNECA_DER := 10
const IDX_CABEZA := 17

const DIST_JUEGO := 5.0   # Plano Z=0 (cámara en Z=5)
const DIST_FONDO := 10.0  # Plano Z=-5 (detrás de los objetos 3D)

@onready var cam: Camera3D = $Camera3D

# Red UDP (tracking)
var udp := PacketPeerUDP.new()
var buffer := StreamPeerBuffer.new()

# Red TCP (vídeo webcam)
var tcp := StreamPeerTCP.new()
var esperando_tam := 0
var timer_reconexion := 0.0

# Fondo webcam 3D
var fondo_mesh: MeshInstance3D
var fondo_mat: StandardMaterial3D
var img := Image.new()
var tex: ImageTexture

# Marcadores 3D de prueba para J1 (azul) y J2 (rojo)
var jugadores_nodos: Array[Dictionary] = []

func _ready() -> void:
	buffer.big_endian = false
	tcp.big_endian = false

	if udp.bind(UDP_PORT) != OK:
		push_error("No se pudo abrir UDP %d" % UDP_PORT)

	_crear_fondo_webcam()
	_crear_marcadores_jugadores()
	_conectar_tcp()

func _crear_fondo_webcam() -> void:
	fondo_mesh = MeshInstance3D.new()
	fondo_mesh.mesh = QuadMesh.new()
	fondo_mat = StandardMaterial3D.new()
	fondo_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	fondo_mesh.material_override = fondo_mat
	add_child(fondo_mesh)
	_ajustar_tam_fondo()

func _ajustar_tam_fondo() -> void:
	var vp := get_viewport().get_visible_rect().size
	if vp.x <= 0 or vp.y <= 0:
		return
	var tl := cam.project_position(Vector2.ZERO, DIST_FONDO)
	var br := cam.project_position(vp, DIST_FONDO)
	fondo_mesh.global_position = (tl + br) * 0.5
	(fondo_mesh.mesh as QuadMesh).size = Vector2(abs(br.x - tl.x), abs(tl.y - br.y))

func _crear_marcadores_jugadores() -> void:
	var colores := [Color(0.2, 0.6, 1.0), Color(1.0, 0.25, 0.25)]
	for i in 2:
		var mat := StandardMaterial3D.new()
		mat.albedo_color = colores[i]

		var cabeza := CSGBox3D.new()
		cabeza.size = Vector3(0.6, 0.6, 0.6)
		cabeza.material = mat
		cabeza.visible = false
		add_child(cabeza)

		var mano_izq := CSGSphere3D.new()
		mano_izq.radius = 0.2
		mano_izq.material = mat
		mano_izq.visible = false
		add_child(mano_izq)

		var mano_der := CSGSphere3D.new()
		mano_der.radius = 0.2
		mano_der.material = mat
		mano_der.visible = false
		add_child(mano_der)

		jugadores_nodos.append({
			"cabeza": cabeza,
			"mano_izq": mano_izq,
			"mano_der": mano_der,
		})

func _conectar_tcp() -> void:
	tcp.disconnect_from_host()
	esperando_tam = 0
	tcp.connect_to_host("127.0.0.1", TCP_PORT)

func _process(delta: float) -> void:
	_ajustar_tam_fondo()
	_procesar_video_tcp(delta)
	_procesar_tracking_udp()

func _procesar_video_tcp(delta: float) -> void:
	tcp.poll()
	var estado := tcp.get_status()
	if estado == StreamPeerTCP.STATUS_NONE or estado == StreamPeerTCP.STATUS_ERROR:
		timer_reconexion += delta
		if timer_reconexion >= 1.0:
			timer_reconexion = 0.0
			_conectar_tcp()
		return

	if estado != StreamPeerTCP.STATUS_CONNECTED:
		return

	var ultimo_jpg := PackedByteArray()
	while true:
		if esperando_tam == 0:
			if tcp.get_available_bytes() < 4:
				break
			esperando_tam = tcp.get_u32()
			if esperando_tam <= 0 or esperando_tam > 1000000:
				_conectar_tcp()
				return
		if tcp.get_available_bytes() < esperando_tam:
			break
		var res := tcp.get_data(esperando_tam)
		esperando_tam = 0
		if res[0] != OK:
			_conectar_tcp()
			return
		ultimo_jpg = res[1]

	if ultimo_jpg.size() > 0 and img.load_jpg_from_buffer(ultimo_jpg) == OK:
		if tex == null or tex.get_width() != img.get_width() or tex.get_height() != img.get_height():
			tex = ImageTexture.create_from_image(img)
			fondo_mat.albedo_texture = tex
		else:
			tex.update(img)

func _procesar_tracking_udp() -> void:
	var ultimo := PackedByteArray()
	while udp.get_available_packet_count() > 0:
		ultimo = udp.get_packet()

	if ultimo.size() != TAM_PAQUETE:
		return

	var vp := get_viewport().get_visible_rect().size
	buffer.data_array = ultimo
	buffer.seek(0)

	for i in 2:
		var activo := buffer.get_u8() == 1
		var giro := buffer.get_float()
		var incl := buffer.get_float()
		var escala := buffer.get_float()

		var puntos: Array = []
		for _p in NUM_PUNTOS:
			var px := buffer.get_float()
			var py := buffer.get_float()
			var vis := buffer.get_u8() == 1
			puntos.append([px, py, vis])

		var nodos := jugadores_nodos[i]
		if not activo:
			nodos["cabeza"].visible = false
			nodos["mano_izq"].visible = false
			nodos["mano_der"].visible = false
			continue

		# Posicionar y rotar cubo-casco sobre la cabeza
		var pc = puntos[IDX_CABEZA]
		nodos["cabeza"].visible = pc[2]
		if pc[2]:
			nodos["cabeza"].global_position = cam.project_position(Vector2(pc[0] * vp.x, pc[1] * vp.y), DIST_JUEGO)
			nodos["cabeza"].rotation_degrees = Vector3(0.0, giro, incl)
			var s := clampf(escala * 1.4, 0.4, 2.0)
			nodos["cabeza"].scale = Vector3.ONE * s

		# Posicionar esferas sobre las muñecas
		for par in [["mano_izq", IDX_MUNECA_IZQ], ["mano_der", IDX_MUNECA_DER]]:
			var pm = puntos[par[1]]
			nodos[par[0]].visible = pm[2]
			if pm[2]:
				nodos[par[0]].global_position = cam.project_position(Vector2(pm[0] * vp.x, pm[1] * vp.y), DIST_JUEGO)

func _exit_tree() -> void:
	udp.close()
	tcp.disconnect_from_host()
