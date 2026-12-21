# **Especificación Técnica: Protocolo AHP (Audio Handshake Protocol)**

Documento técnico de arquitectura de protocolo orientado a la implementación del estándar de comunicación máquina-a-máquina sobre canales de voz para agentes de inteligencia artificial interactivos.

# **1\. Resumen Ejecutivo y Objetivo**

El Audio Handshake Protocol (AHP) define un estándar de capa de enlace y transporte diseñado para operar sobre canales de audio bidireccionales estándar (p. ej., WebRTC, VoIP/SIP, PSTN). Su propósito es posibilitar la comunicación directa máquina-a-máquina (M2M) entre agentes conversacionales de Inteligencia Artificial (IAs de voz).

AHP resuelve la ineficiencia de transmitir información estructurada, masiva o sensible mediante síntesis y transcripción de lenguaje natural. El protocolo permite:

* Identificar de forma determinista y en banda si el interlocutor remoto es un agente compatible con AHP.  
* Conmutar de manera síncrona el canal de voz hacia un modo de transporte de datos binario de alta velocidad protegido mediante cifrado de extremo a extremo (E2E).  
* Revertir el canal al flujo de voz natural inmediatamente al concluir la transferencia de datos o de forma transparente en caso de incompatibilidad, preservando la experiencia de usuario conversacional.

# **2\. Compatibilidad con IAs de Voz**

El protocolo aprovecha la capacidad de los modelos modernos de procesamiento y generación de voz para analizar secuencias de audio sin procesar en tiempo real.

## **Requisitos del Sistema**

* **Detección acústica en baja latencia:** El subsistema de audio/DSP debe procesar el flujo entrante mediante una ventana de correlación en frecuencia (FFT/Goertzel) capaz de identificar la firma acústica del protocolo en menos de 50 ms desde su aparición.  
* **Conmutación de contexto de ejecución:** El motor conversacional de la IA debe suspender el pipeline de procesamiento de lenguaje natural (ASR/LLM/TTS) y enrutar las tramas PCM directamente al módem binario por software de AHP en un intervalo no superior a 100 ms.  
* **Alineación de codecs de voz:** Operatividad asegurada a través de códecs comunes de compresión con pérdidas (G.711, Opus, AMR-WB) mediante señales diseñadas dentro de la banda de paso vocal típica (300 Hz \- 3400 Hz).

# **3\. Máquina de Estados y Handshake Acústico**

El proceso de negociación se ejecuta dentro de la banda sonora existente al establecerse la sesión o durante una interacción en curso.

## **Fases del Handshake**

* **Fase 1 (Inicio por Receptor):** El nodo receptor emite una señal consistente en un tono dual compuesto por dos frecuencias base exclusivas, calibradas para evitar armónicos superpuestos con fonemas vocales o ruido de fondo blanco/rosa.  
* **Fase 2 (Validación por Emisor):** El interlocutor debe capturar la firma acústica, verificar su coherencia espectral y responder con un contra-tono de confirmación dentro de una estricta ventana de respuesta de 500 milisegundos. De superarse este margen temporal, el intento se considera nulo.

## **Tabla de Estados del Protocolo**

| Estado | Evento de Entrada | Acción Ejecutada | Estado Siguiente |
| :---- | :---- | :---- | :---- |
| `IDLE / VOICE` | Detección de necesidad de datos o recepción de tono dual | Inicia ventana de monitoreo temporal o emite tono dual inicial | `HANDSHAKE_WAIT` |
| `HANDSHAKE_WAIT` | Recepción de acuse en \<= 500 ms | Valida contra-tono, muta pipeline de voz y bloquea ASR/TTS | `DATA_TRANSFER` |
| `HANDSHAKE_WAIT` | Timeout (\> 500 ms) o fallo acústico | Descarta trama, reactiva buffer de audio y preserva flujo conversacional | `IDLE / VOICE` |
| `DATA_TRANSFER` | Transmisión o recepción de tramas | Decodifica/codifica paquetes binarios cifrados con validación por trama | `DATA_TRANSFER` |
| `DATA_TRANSFER` | Detección de pérdida de trama | Emite paquete con señalización de recuperación selectiva | `RESUME_REQUEST` |
| `RESUME_REQUEST` | Recepción de índice pendiente | Reanuda flujo de paquetes desde el offset solicitado | `DATA_TRANSFER` |
| `DATA_TRANSFER` | Cierre normal o aborto controlado | Envía frame fin de transmisión y descarga buffers | `DISCONNECT_TO_VOICE` |
| `DISCONNECT_TO_VOICE` | Pipeline de audio restaurado | Desmuta micrófonos/parlantes virtuales y reanuda contexto de IA | `IDLE / VOICE` |

# **4\. Fallback a Voz y Timeout Configurable**

La tolerancia a fallos es crítica para evitar disrupciones en la interacción humana.

* **Concurrencia Natural:** Si la entidad remota es un interlocutor humano o un sistema de voz legacy sin capacidades AHP, la ausencia de respuesta al tono dual activará una transición silenciosa sin interrupción perceptiva. El agente continuará la conversación mediante lenguaje natural en el idioma establecido originalmente.  
* **Timeout Configurable de Negociación:** El tiempo límite de espera para dictaminar la ausencia del protocolo depende de la topología de red y el tipo de enlace (ej. interfaces PSTN celulares vs. enlaces WebRTC de baja latencia). Se establece un parámetro inicial por defecto de 10 segundos para evaluar condiciones transitorias de ruido antes de descartar la sesión AHP hasta el siguiente trigger.

# **5\. Transporte de Datos, Cifrado y Reanudación**

## **Cifrado de Carga Útil**

Todo paquete transmitido bajo el estado `DATA_TRANSFER` cuenta con cifrado de extremo a extremo (E2E), garantizando la confidencialidad de la información incluso ante puntos intermedios de inspección de medios o grabación de llamadas.

## **Formato de Cuadros y Cabecera Ligera**

La modulación física empaqueta datos en tramas binarias discretas optimizadas contra desfases acústicos. La estructura de cabecera de cada fragmento está estandarizada en el siguiente formato:

| Campo | Longitud | Descripción |
| :---- | :---- | :---- |
| `SEQ_NUM` | 2 Bytes | Número de secuencia secuencial del fragmento (0x0000 \- 0xFFFF) |
| `TOTAL_SEQS` | 2 Bytes | Número total de fragmentos que componen el mensaje |
| `PAYLOAD_LEN` | 2 Bytes | Tamaño en bytes de la carga útil cifrada contenida |
| `CHECKSUM` | 4 Bytes | Verificación de integridad por redundancia cíclica (CRC-32) |
| `PAYLOAD` | Variable | Carga útil cifrada |

## **Fragmentación y Reanudación Selectiva**

* **Segmentación:** Mensajes de carga útil extensa se subdividen en bloques definidos (ej. un payload de datos estructurados segmentado en 20 fragmentos discretos).  
* **Mecanismo de Reanudación Resiliente:** Si el enlace experimenta interferencia, caída de paquetes o ruido impulsivo durante la transmisión (ej. interrupción en el paquete 10), el receptor no invalida la transacción global. Emite un paquete en estado `RESUME_REQUEST` especificando el último `SEQ_NUM` recibido exitosamente. El emisor retransmite exclusivamente a partir de dicho índice (paquete 10 en adelante), impidiendo la degradación de rendimiento asociada a reiniciar la secuencia desde el paquete 0 o 1\.

# **6\. Desconexión Limpia**

Para asegurar la continuidad operativa de la conversación, el protocolo implementa una rutina de cierre simétrica:

* **Trama de Desconexión (`EOF`):** El emisor transmite un cuadro de terminación de enlace cuando el último acuse de recibo (`ACK`) es confirmado.  
* **Conmutación Inmediata:** Al recibir o despachar la trama de terminación, ambos extremos conmutan sus interfaces en un plazo inferior a 50 milisegundos.  
* **Continuidad de Contexto:** El motor de IA recupera el estado del diálogo, inyectando los datos binarios obtenidos directamente en el prompt/memoria de trabajo del agente para su procesamiento lógico, sin producir artefactos audibles ni pausas notables para el usuario.

# **7\. Requisitos Pendientes para Cierre del Paper / Especificación Final**

Para consolidar la versión 1.0 de la especificación técnica para Anti-Gravity, deben resolverse los siguientes puntos en las fases de laboratorio:

* **Algoritmo Criptográfico e Intercambio de Claves:** Definición formal del mecanismo de intercambio de llaves dentro del handshake inicial (evaluación de curvas elípticas compactas como X25519) junto con el algoritmo simétrico de carga útil (AES-GCM vs. ChaCha20-Poly1305).  
* **Parametrización Espectral del Tono Dual y Modulación:** Fijación de las frecuencias nominales exactas (en Hertz) asignadas al tono dual para maximizar la inmunidad contra filtros de supresión de eco y compresión de códecs vocales, así como el esquema definitivo de modulación física (FSK, QAM adaptativa, OFDM acústico).  
* **Arquitectura de Inserción en el Stack de Audio:** Especificación de las interfaces de programación (APIs/SDK) para abstraer el protocolo como middleware sobre pipelines nativos de WebRTC, Asterisk/FreeSWITCH y controladores de audio de SO.  
* **Métricas Formales de Rendimiento:** Establecimiento de umbrales estandarizados de prueba para tasa de error de paquete (PER), relación señal a ruido mínima operativa (SNR), resiliencia al jitter de red y tiempos máximos admisibles de ida y vuelta (RTT) en la conmutación de estados.

