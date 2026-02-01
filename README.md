# Implementación de un sistema de prueba de sonido para el control de calidad en dispositivos electrónicos domóticos

## Trabajo de Fin de grado en Ingeniería Electrónica Industrial y Automática

## Autor

Jesús García Sánchez

## Resumen

Este proyecto se resume en el diseño y la implementación de un sistema destinado a comprobar el
correcto funcionamiento de la emisión y recepción de sonido, que se integra en un banco de pruebas
orientado a dispositivos domóticos. Para el desarrollo y las pruebas se utilizan unas pantallas
domóticas como dispositivos de referencia sobre los que se implementa la aplicación, utilizadas
como videoportero o como medio de comunicación con otros dispositivos inteligentes. Aunque la
aplicación tiene un enfoque general, de modo que pueda adaptarse a distintos dispositivos en los
que se desee evaluar entradas y salidas de audio.

El estudio se centra en la transmisión y recepción de voz, dado que los dispositivos objeto de
la prueba pueden utilizarse en aplicaciones como videoporteros o en sistemas de interacción con
dispositivos inteligentes, entre otros. Por lo que el proyecto se enfoca en asegurar la calidad de los
altavoces y micrófonos en condiciones representativas de uso real.

El sistema es diseñado para funcionar en un banco de pruebas en el que se prueba otras funcio
nalidades de la pantalla, como pueden ser la función táctil, la iluminación, la Board Control Unit
(BCU) o el sistema de proximidad. Por lo que hay que adaptar la prueba de sonido de manera
que no afecte a ninguna de las demás pruebas, a la vez que se garantiza una evaluación fiable,
precisa y repetible de la misma. Para llevar esto a cabo, no se realiza ninguna modificación de las
dimensiones de la caja de pruebas ni se alteran ninguno de los elementos existentes, garantizando
así que no afecta al funcionamiento de ninguna de las pruebas.

Para poder llevar acabo el análisis del sonido se desarrolla un programa en Python, debido
a su equilibrio entre potencia y flexibilidad, contando con un amplio ecosistema de librerías que
permiten procesamientos de señales, análisis espectral y obtención de características de manera
eficiente. Por otra parte, la interfaz que el operario utiliza en producción se realiza en Visual Basic
.NET, ya que se integra en otra aplicación que ya se utiliza en producción, de manera que puedan
seguir trabajando en un entorno familiarizado.

La integración del sistema incluye la comunicación entre el programa desarrollado en Python y
el banco de pruebas, la ejecución del programa desde la interfaz de usuario y la puesta en marcha
en el entorno de producción.

## Objetivos

Para poder desarrollar y completar el proyecto, se establecen a continuación los objetivos que
marcan las distintas etapas de trabajo y las tareas necesarias para su correcta realización:

- Analizar el hardware cuya verificación se quiere llevar a cabo.
- Estudiar la integración del sistema de prueba de audio y analizar las condiciones y características de la prueba.
- Seleccionar los elementos necesarios para la realización de las pruebas de sonido.
- Diseñar la solución del sistema de prueba de sonido que permita verificar de manera automática el correcto funcionamiento de micrófonos y altavoces.
- Desarrollar las herramientas necesarias para llevar a cabo la ejecución de la prueba de sonido.
- Automatizar el sistema de prueba de sonido para permitir evaluaciones eficientes, consistentes y repetibles del funcionamiento del micrófono y los altavoces en los dispositivos electrónicos domóticos.

## Estructura del repositorio

En el directorio principal del proyecto se encuentran los siguientes archivos y carpetas:

- **app/**  
  Contiene toda la lógica y los módulos que conforman el sistema.  
  Estos componentes son utilizados por el archivo principal para ejecutar el funcionamiento completo de la aplicación.

- **tests/**  
  Incluye las pruebas desarrolladas a lo largo del proyecto, utilizadas para verificar y validar el correcto funcionamiento del sistema durante su desarrollo.

- **main.py**  
  Archivo principal y punto de entrada de la aplicación.  
  Actúa como controlador general, coordinando el uso de los módulos definidos en la carpeta `app`.

- **README.md**  
  Archivo de documentación del proyecto, donde se describe su propósito, estructura y forma de uso.

- **requirements.txt**  
  Lista de dependencias necesarias para la correcta instalación y ejecución del proyecto.

## Puesta en marcha

Para la correcta ejecución del sistema, es necesario que el PC esté conectado al banco de pruebas.

Una vez realizada la conexión, se debe ejecutar el archivo principal `main.py` desde la línea de comandos, indicando el argumento correspondiente según la prueba que se quiera realizar:

```bash
python main.py          # Usa el perfil 'base'
python main.py z50      # Usa el perfil 'z50'
python main.py z70v2    # Usa el perfil 'z70v2'
python main.py z100     # Usa el perfil 'z100'
```
## Módulos principales para el análisis

### capture.py
Módulo encargado de la emisión y captura de audio desde dispositivos externos. Gestiona la comunicación con la pantalla domótica mediante sockets, la reproducción de tonos de referencia, y la grabación de audio tanto desde el PC como desde el dispositivo bajo prueba. Devuelve los datos capturados en memoria (numpy arrays) para su posterior análisis.

### filter.py
Implementa un filtro paso banda multitono en el dominio de la frecuencia. Separa la señal de audio en dos componentes: la señal filtrada que contiene únicamente las bandas de frecuencias objetivo, y el residuo que representa el resto de la señal. Esta separación permite analizar de forma independiente los tonos deseados y el ruido/distorsión presente.

### tone_analyzer.py
Analiza las características de los tonos presentes en la señal filtrada. Verifica que las frecuencias detectadas se correspondan con las frecuencias nominales esperadas, que las amplitudes estén dentro de los rangos establecidos, y evalúa el equilibrio entre canales. Permite autoajuste de frecuencias y compara los niveles medidos con referencias configurables por perfil.

### noise_analyzer.py
Calcula métricas de calidad de audio relacionadas con ruido y distorsión armónica. A partir de la señal filtrada y el residuo, determina el THD+N (distorsión armónica total más ruido), SNR (relación señal-ruido) y THD (distorsión armónica total). Incluye detección automática de armónicos y enmascaramiento de frecuencias fundamentales para un análisis preciso del ruido de fondo