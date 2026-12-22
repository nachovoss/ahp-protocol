# Protocolo AHP

La especificación normativa de la versión experimental 0.3 está en [SPEC.md](SPEC.md). Este documento histórico se conserva como enlace para evitar definiciones incompatibles del formato.

El extremo llamante envía un único registro. La cabecera tiene 12 bytes. El intercambio de claves es obligatorio y los reenvíos identifican el primer fragmento ausente. El receptor puede entregar el registro aunque el emisor desconozca el resultado. Consulta los [vectores](test_vectors/session.json) y los [límites de seguridad](SECURITY.md).
