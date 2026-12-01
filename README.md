# Challenge Lab: mantenimiento predictivo industrial

Proyecto académico: cuatro lecturas de sensores se clasifican en operación normal (0), mantenimiento preventivo (1) o fallo crítico (2). Groq genera un dictamen u orden de trabajo a petición del usuario.

## 1. Preparar Python (Windows / PowerShell)

Abre esta carpeta en VS Code. Usa Python 3.13 y crea un entorno virtual:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

En VS Code selecciona el intérprete `.venv\Scripts\python.exe` mediante `Python: Select Interpreter`.

## 2. Revisar el dataset

`sensores_planta.csv` conserva los 24 registros originales y agrega seis ejemplos sintéticos (dos por cada estado) al final. Hay 30 registros y 10 ejemplos por clase. Las entradas son temperatura_c, vibracion_mms, horas_operacion y presion_psi; estado es la variable objetivo.

## 3. Entrenar y capturar el accuracy

```powershell
.\.venv\Scripts\python.exe entrenar.py
```

El script elimina nulos con dropna(), divide 80/20 con estratificación, entrena un RandomForestClassifier con semilla 42, imprime accuracy_score y matriz de confusión y exporta modelo_mantenimiento.pkl solo si alcanza 80%.

Toma una captura real de la terminal cuando se muestre el accuracy. Un resultado alto en seis observaciones de prueba de este dataset sintético no demuestra capacidad de predicción industrial.

## 4. Configurar Groq

Accede a https://console.groq.com/keys y configura tu propia API Key. No la pegues en el chat ni en app.py.

Copia `.streamlit/secrets.example.toml` como `.streamlit/secrets.toml` y sustituye el texto de ejemplo por tu clave:

```toml
GROQ_API_KEY = "tu_clave_real"
```

El archivo real está excluido mediante .gitignore. El proyecto funciona para diagnóstico ML aunque falte la clave; la generación real queda pendiente hasta configurarla.

## 5. Ejecutar el dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Abre http://localhost:8501. Selecciona un caso en la barra lateral o modifica las cuatro lecturas. Verás cuatro tarjetas, diagnóstico y probabilidades. Usa el botón de Groq para generar el documento; puedes descargarlo en Markdown. Al cambiar las lecturas se retira el documento anterior para evitar confundir diagnósticos.

Groq se consulta con client.models.list(). Se filtran modelos de audio, moderación y embeddings, se priorizan los candidatos Llama activos y se prueba compatibilidad con chat. Los errores de clave, cuota o conexión no ocultan la clasificación ML. No se incluye una orden simulada como si hubiera sido generada por la API.

## 6. Matriz de pruebas del challenge

| Caso | Temperatura | Vibración | Horas | Presión | Verificación |
|---|---:|---:|---:|---:|---|
| Estable | 60 | 1.5 | 300 | 92 | Estado 0, verde, dictamen breve |
| Preventivo | 80 | 4.5 | 2000 | 116 | Estado 1, amarillo, orden preventiva |
| Crítico | 98 | 8.8 | 4000 | 146 | Estado 2, rojo, paro seguro y EPP |
| Desacoplamiento | Cualquier caso | | | | Ejecutar app.py sin el CSV; debe seguir funcionando con el .pkl |
| Resiliencia | Clave inválida o cuota agotada | | | | La app muestra un aviso y conserva el diagnóstico |

Con clave válida comprueba que la orden incluya Folio, Diagnóstico, exactamente 3 Acciones Técnicas y Equipo de Seguridad (EPP). Para estado 2 debe exigir protocolo de paro seguro y aislamiento de energías por personal autorizado.

## 7. Subir a GitHub

Crea un repositorio para este proyecto. Sube app.py, entrenar.py, sensores_planta.csv, modelo_mantenimiento.pkl, requirements.txt, .gitignore y este README. Puedes incluir `.streamlit/secrets.example.toml`; nunca subas secrets.toml ni .venv.

## 8. Desplegar en Streamlit Community Cloud

En https://share.streamlit.io conecta el repositorio, selecciona la rama y app.py como archivo principal. Selecciona Python 3.13 si está disponible, conservando las versiones de requirements.txt. En Advanced settings / Secrets introduce GROQ_API_KEY en formato TOML; guarda y despliega. Repite los tres casos principales en la URL pública.

## 9. Evidencias que debes entregar

- URL pública de Streamlit Community Cloud.
- URL del repositorio GitHub.
- Captura de la terminal con el accuracy real.
- Captura de una orden real generada por Groq en la aplicación.

Documentación oficial:

- https://docs.streamlit.io/get-started/installation/command-line
- https://docs.streamlit.io/develop/concepts/connections/secrets-management
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app
- https://console.groq.com/docs/models
