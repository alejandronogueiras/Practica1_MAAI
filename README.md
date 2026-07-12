# Práctica 1 - Modelos Avanzados de Aprendizaje Automático I

Colección de 6 ejercicios de la asignatura **Modelos Avanzados de Aprendizaje Automático I**,
implementadas en **Julia**. Cubren desde la carga y preprocesado de datos hasta arquitecturas de
redes neuronales, aprendizaje incremental y aprendizaje en flujo de datos con deriva de concepto.

##  Ejercicios

### 1. Carga de datasets
Funciones de carga y preprocesado para 4 tipos de fuentes de datos: el repositorio
[PMLB](https://epistasislab.github.io/pmlb/) (85 datasets de clasificación binaria), imágenes de
referencia (Lena, Cameraman, Peppers...), el dataset **MNIST**, y **Electricity** (el dataset de
Stream Learning usado en el ejercicio 5). Incluye codificación cíclica de atributos (senos/cosenos)
para variables como el día de la semana.

### 2. Redes en cascada (Cascade-Correlation)
Implementación de redes neuronales en cascada con `Flux.jl`: parten de una red sin capas ocultas
y van añadiendo neuronas una a una, entrenando primero solo la neurona nueva (congelando el
resto de la red) y después la red completa. Se compara el resultado frente a una RNA clásica con
una capa oculta equivalente.

### 3. Redes de Hopfield
Redes de memoria asociativa para dos tareas: **reconstrucción de imágenes** corrompidas (con
ruido o recortadas) a partir del patrón almacenado más parecido, y **clasificación de dígitos de
MNIST** por comparación con plantillas promediadas por clase.

### 4. SVM incremental (ISVM)
Implementación de un SVM incremental: en lugar de reentrenar desde cero con cada lote nuevo de
datos, se conservan los vectores de soporte del entrenamiento anterior y se combinan con el
nuevo lote, usando `MLJ` + `LIBSVM`. Incluye todas las funciones de manejo de lotes (`Batch`) que
se reutilizan en los ejercicios 5 y 6.

### 5. Stream Learning
Simulación de un entorno de aprendizaje en flujo de datos continuo sobre el dataset **Electricity**
(con deriva de concepto conocida), comparando tres enfoques: SVM clásico con ventana deslizante
como memoria, SVM incremental (ISVM, con antigüedad de vectores de soporte), y kNN con ventana
deslizante. Incluye implementación propia de kNN (distancias euclídeas vectorizadas, k-vecinos más
cercanos).

### 6. Modelos híbridos (kNN + SVM)
Modelo híbrido *lazy*: para cada instancia a clasificar, se buscan sus k vecinos más cercanos (kNN)
para definir una región local, y se entrena un SVM lineal *ad hoc* solo con esos vecinos — bajo la
idea de que una frontera de decisión globalmente compleja puede ser localmente sencilla.

##  Estructura del repositorio

```
Practica1_MAAI/
├── main.jl              # Ejercicios 1-3: carga de datos, redes en cascada, Hopfield
├── ejercicios456/         # Ejercicios 4-6: SVM incremental, Stream Learning, modelos híbridos
├── autocorreccion.jl    # Tests de autocorrección
├── datasets/             # Datos de entrada (PMLB, imágenes, MNIST, Electricity)
└── images/                # Recursos de imagen usados en los ejercicios
```
