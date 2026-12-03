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

<!-- Completar con la tabla de la Parte 5 del notebook final -->

| Modelo | F1-macro CV (DS1) | F1-macro DS2 | Parámetros |
|---|---|---|---|
| HuBERT-ECG fine-tuning + R-R | 0.506 | … | 30.7 M |
| CNN 1D | 0.491 | … | 277.6 k |
| … | … | … | … |

## Estructura del repositorio

```
├── README.md
├── requirements.txt
├── notebooks/
│   ├── Avance1_Exploracion_ECG.ipynb   # exploración inicial (CSV de Kaggle)
│   ├── Avance2_RR.ipynb                # dataset reconstruido, CV por paciente, MLP, CNN 1D, R-R
│   ├── Avance3.ipynb                   # CNN + LSTM/GRU, Transformer, HuBERT-ECG
│   └── Proyecto_Final_ECG.ipynb        # curvas, modelos finales, evaluación en DS2 y análisis
├── presentacion/
│   └── Presentacion_Final.pdf
└── figuras/                            # figuras generadas por los notebooks
```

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
  - Transformer desde cero;
  - HuBERT-ECG congelado y con fine-tuning.

  Cada uno con y sin las características R-R.

## Referencias

- de Chazal, P., O'Dwyer, M., & Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Transactions on Biomedical Engineering*, 51(7), 1196–1206.
- Coppola, E., Savardi, M., Massussi, M., et al. (2024). HuBERT-ECG: a self-supervised foundation model for broad and scalable cardiac applications. *medRxiv*.
- Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), 45–50.
- ANSI/AAMI EC57: Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.
