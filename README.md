# Clasificación de latidos cardiacos (ECG) con Deep Learning

Proyecto final de **Redes Neuronales y Aprendizaje Profundo**: Lic. en Inteligencia Artificial, UAEM (CInC).
Autor: **Enrique Lisandro Flores Brito**.

Cada latido de la base **MIT-BIH Arrhythmia** se clasifica en las clases del estándar AAMI:

| Clase | Significado |
|---|---|
| N | Normal (y bloqueos de rama) |
| S | Ectópico supraventricular: llega antes de tiempo con forma casi normal |
| V | Ectópico ventricular: QRS ancho y deforme |
| F | Fusión de un latido normal y uno ventricular |

La evaluación es **inter-paciente**: ningún paciente aparece a la vez en entrenamiento y en prueba. Se usa la partición de de Chazal et al. (2004): DS1 para desarrollo y DS2 para la prueba final.

## Resultados

Prueba final en **DS2** (47,435 latidos de 21 pacientes que ningún modelo vio). Los modelos están ordenados por F1-macro en DS2. Columnas:
- **F1-macro**: promedio del F1 de las 4 clases, así que cada clase pesa igual;
- **IC 95 %**: bootstrap remuestreando los 21 pacientes de DS2;
- **F1 CV**: F1-macro *out-of-fold* de la validación cruzada por paciente en DS1;
- **Exact. bal.**: promedio de la sensibilidad (recall) de las 4 clases;
- **Tiempos**: medidos en una GPU T4.

| Modelo | F1-macro DS2 [IC 95 %] | F1 CV | Exactitud | Exact. bal. | Parámetros (entrenables) | Entrenamiento (min) | µs/latido |
|---|---|---|---|---|---|---|---|
| HuBERT congelado + R-R | **0.567** [0.46, 0.60] | 0.481 | 0.926 | **0.573** | 30.70 M (0.23 M) | 0.8 | 686 |
| HuBERT fine-tuning | 0.557 [0.50, 0.58] | 0.504 | 0.929 | 0.546 | 30.70 M (28.07 M) | 6.1 | 708 |
| **HuBERT fine-tuning + R-R** ★ | 0.528 [0.49, 0.57] | **0.506** | 0.918 | 0.520 | 30.70 M (28.07 M) | 6.1 | 704 |
| HuBERT congelado | 0.528 [0.46, 0.55] | 0.479 | 0.920 | 0.524 | 30.70 M (0.23 M) | 0.8 | 686 |
| CNN + LSTM + R-R | 0.518 [0.44, 0.54] | 0.470 | **0.933** | 0.503 | 98.0 k (97.6 k) | 2.2 | 40 |
| CNN + GRU + R-R | 0.493 [0.44, 0.54] | 0.464 | 0.930 | 0.488 | 85.8 k (85.4 k) | 1.0 | 41 |
| CNN 1D + R-R | 0.493 [0.44, 0.57] | 0.475 | 0.928 | 0.490 | 279.7 k (279.4 k) | 0.4 | 24 |
| CNN 1D | 0.491 [0.43, 0.57] | 0.491 | 0.909 | 0.489 | 277.6 k (277.3 k) | 0.7 | 72 |
| CNN + GRU | 0.471 [0.39, 0.52] | 0.429 | 0.851 | 0.530 | 85.7 k (85.3 k) | 3.9 | 39 |
| MLP + R-R | 0.431 [0.35, 0.53] | 0.459 | 0.900 | 0.458 | 74.7 k | 0.3 | 16 |
| Solo R-R | 0.423 [0.35, 0.50] | 0.433 | 0.915 | 0.470 | 756 | 0.1 | 10 |
| MLP | 0.397 [0.32, 0.46] | 0.426 | 0.887 | 0.432 | 72.6 k | 0.2 | 20 |
| CNN + LSTM | 0.393 [0.35, 0.42] | 0.369 | 0.867 | 0.423 | 97.8 k (97.4 k) | 1.6 | 44 |

★ **Modelo final del proyecto.** Se eligió por tener el mejor F1-macro en la validación cruzada, antes de ver DS2. En DS2 quedó tercero, pero los intervalos de confianza de los mejores modelos se traslapan, así que no hay un ganador claro. No se cambió la elección para no usar DS2 en ninguna decisión.

Notas sobre la tabla:
- La exactitud engaña: decir siempre "N" daría 0.89.
- En los modelos HuBERT congelado, los tiempos incluyen el paso de los latidos por HuBERT.
- En el notebook final también se reportan MCC, AUPRC-macro y las métricas de cada clase.

**Estándar AAMI: clases S y V en DS2** (en %; Se = sensibilidad, +P = valor predictivo positivo):

| Modelo | Se S | +P S | Se V | +P V |
|---|---|---|---|---|
| CNN 1D | 13.4 | 26.9 | 82.6 | 78.6 |
| CNN + LSTM + R-R | 20.2 | 59.4 | 82.3 | 77.0 |
| HuBERT congelado + R-R | 47.0 | 52.0 | 85.3 | 75.9 |
| HuBERT fine-tuning | 29.4 | 35.6 | 87.0 | 90.5 |
| HuBERT fine-tuning + R-R | 23.8 | 30.8 | 85.8 | 87.5 |
| de Chazal et al. (2004), 2 derivaciones | 75.9 | 38.5 | 77.7 | 81.9 |

### Hallazgos principales

- **El preentrenamiento es lo que más ayuda:** los 4 modelos HuBERT-ECG quedan arriba en DS2 (F1-macro 0.53–0.57).
- **Las diferencias entre los mejores caben en los IC 95 %:** no hay un ganador claro.
- **El R-R ayuda donde el modelo lo aprovecha:** CNN + LSTM pasa de 0.39 a 0.52 y HuBERT congelado de 0.53 a 0.57.
- **Por clase:**
  - **N** (F1 0.90–0.97) y **V** (hasta 0.89) se aprenden bien. En V, HuBERT fine-tuning supera a de Chazal (Se 87 %, +P 91 %).
  - **S** es la clase difícil: su QRS es casi normal y lo distingue el ritmo. Los modelos que aprovechan el R-R (HuBERT congelado, CNN + LSTM) son los mejores en S.
  - **F** prácticamente no se aprende: en DS1 el 90 % viene del registro 208 y en DS2 el 94 % del 213.
- **Curvas de aprendizaje:** todos los modelos profundos sobreajustan a los pacientes de entrenamiento. El F1 de entrenamiento llega a 0.86–1.00 y el de validación no pasa de 0.32–0.45. Por eso el *early stopping* fue indispensable. Solo R-R no sobreajusta, porque su capacidad es muy limitada.
- **Limitaciones:**
  - solo 22 pacientes de entrenamiento;
  - F de un solo paciente;
  - una sola derivación (MLII) a 100 Hz;
  - sin búsqueda de hiperparámetros para HuBERT;
  - el modelo elegido por CV (fine-tuning + R-R) no fue el mejor en DS2.

## Estructura del repositorio

```
├── README.md
├── requirements.txt
├── notebooks/
│   ├── Avance1_Exploracion_ECG.ipynb   # exploración inicial (CSV de Kaggle)
│   ├── Avance2_RR.ipynb                # dataset reconstruido, CV por paciente, MLP, CNN 1D, R-R
│   ├── Avance3.ipynb                   # CNN + LSTM/GRU, HuBERT-ECG
│   └── Proyecto_Final_ECG.ipynb        # curvas, modelos finales, evaluación en DS2 y análisis
├── presentacion/
│   ├── Proyecto_Final_ECG.pdf          # presentación final
│   └── Proyecto_Final_ECG.tex          # fuente LaTeX (Beamer, compilar con XeLaTeX)
└── figuras/                            # figuras y tablas (CSV) generadas por el notebook final
```

Los datos y los modelos entrenados no se suben al repositorio por su tamaño. Los notebooks descargan los datos y reentrenan los modelos (ver *Datos* y *Cómo reproducir*).

## Datos

- **MIT-BIH Arrhythmia Database** (PhysioNet): https://physionet.org/content/mitdb/1.0.0/
  Los notebooks la descargan solos con `wfdb.dl_database("mitdb", ...)`, unos 100 MB.
- **HuBERT-ECG small** (preentrenado): https://huggingface.co/Edoardo-BS/hubert-ecg-small
  Se descarga solo con `transformers` (`trust_remote_code=True`).

Preprocesamiento:
- MLII remuestreada de 360 a 100 Hz y filtrada con un FIR de 0.05–47 Hz;
- ventanas de 5 s centradas en el pico R, escaladas a [-1, 1];
- 4 características R-R relativas al ritmo promedio de cada paciente.

El resultado se guarda en `mitbih_ventanas_5s_100Hz.npz`, de unos 200 MB, para no repetirlo.

## Cómo reproducir

1. Abre `notebooks/Proyecto_Final_ECG.ipynb` en **Google Colab** con GPU (Entorno de ejecución → Cambiar tipo → T4 GPU).
2. Ejecuta todas las celdas. El notebook:
   - monta Google Drive y trabaja en `MyDrive/proyecto_ecg/`;
   - descarga MIT-BIH y reconstruye el dataset si no existe;
   - guarda en Drive cada resultado intermedio (curvas, modelos, predicciones), así que si Colab se desconecta basta con volver a ejecutar.
3. Tiempo aproximado en una T4: de 1.5 a 2 horas.

Para comprobar rápido que todo funciona, pon `PRUEBA = True` en la segunda celda: usa pocos latidos y 1–2 épocas.

Para correrlo localmente:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/Proyecto_Final_ECG.ipynb
```

En el notebook, pon `USAR_DRIVE = False`.

## Protocolo experimental (resumen)

- **Validación cruzada por paciente** en DS1, con 4 pliegues fijos. La métrica principal es el **F1-macro out-of-fold**: cada latido lo predice un modelo que no vio a su paciente.
- Hiperparámetros, estrategia de desbalance y número de épocas se eligen solo con esa validación cruzada. **DS2 se usa una sola vez**, al final.
- **Desbalance:** pesos de clase $\sqrt{w_c}$, comparados con no corregir y con submuestreo de N.
- **Modelos:**
  - MLP, CNN 1D y Solo R-R;
  - CNN + LSTM y CNN + GRU, con búsqueda aleatoria de hiperparámetros;
  - HuBERT-ECG congelado y con fine-tuning.

  Cada uno con y sin las características R-R.

## Referencias

- de Chazal, P., O'Dwyer, M., & Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Transactions on Biomedical Engineering*, 51(7), 1196–1206.
- Coppola, E., Savardi, M., Massussi, M., et al. (2024). HuBERT-ECG: a self-supervised foundation model for broad and scalable cardiac applications. *medRxiv*.
- Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), 45–50.
- ANSI/AAMI EC57: Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.
