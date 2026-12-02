# Laboratorio de la Clase 13: una puerta de calidad

En la Clase 13 evaluamos al agente con su golden: `scripts/evaluar.py` dice cuántas respuestas son correctas y si la trayectoria va en orden. Una evaluación sirve de verdad cuando puede detener algo. Aquí la conviertes en una puerta de calidad: si un modo del agente contesta bien menos de lo que pide el umbral, el script sale con código 1. En la Clase 14, ese código es el que revisa CI antes de aceptar un cambio.

**Al terminar tienes:**

- `bajo_umbral(filas, umbral)` en `scripts/evaluar.py`.
- La opción `--umbral` y el código de salida 1 cuando un modo no pasa.
- Tres tests nuevos en `tests/test_evals.py`, sin red.

**Tiempo:** unos 40 minutos, más lo que tarde la ejecución del paso 5.

## Antes de empezar

Parte del repo como quedó al final de la Clase 13, en una rama tuya:

```bash
git fetch --tags
git switch -c lab-13 clase-13
uv sync
uv run pytest -q tests/test_evals.py
```

Los tests de la clase deben pasar todos antes de cambiar nada. Solo cambias dos archivos: `scripts/evaluar.py` y `tests/test_evals.py`.

## Paso 1. Los tests primero

Al final de `tests/test_evals.py`, agrega estos tres tests. Usan la ayuda `fila(...)` del mismo archivo, que arma una `Fila` sin llamar al LLM:

```python
# ---------- La puerta de calidad (laboratorio de la Clase 13) ----------


def test_bajo_umbral_marca_los_modos_que_no_pasan():
    filas = [fila("react", True), fila("react", False), fila("equipo", True)]
    assert bajo_umbral(filas, 0.8) == ["react"]


def test_justo_en_el_umbral_pasa():
    assert bajo_umbral([fila("react", True), fila("react", False)], 0.5) == []


def test_un_umbral_fuera_de_rango_es_un_error(capsys):
    with pytest.raises(SystemExit):
        evaluar_main(["--umbral", "80"])
    assert "--umbral va de 0 a 1" in capsys.readouterr().err
```

Arriba del archivo, agrega `bajo_umbral` al import de `scripts.evaluar`:

```python
from scripts.evaluar import Fila, bajo_umbral, evaluar_caso, fallas, por_categoria, resumen, tabla
```

**Comprueba:**

```bash
uv run pytest -q tests/test_evals.py
```

Debe salir un error al cargar el archivo: `ImportError: cannot import name 'bajo_umbral'`. Es el rojo esperado: la función todavía no existe.

## Paso 2. `bajo_umbral`

En `scripts/evaluar.py`, entre las funciones `resumen` y `por_categoria`:

```python
def bajo_umbral(filas: list[Fila], umbral: float) -> list[str]:
    """Los modos cuya fracción de respuestas correctas queda debajo del umbral."""
    debajo = []
    for modo in dict.fromkeys(fila.modo for fila in filas):
        suyas = [fila for fila in filas if fila.modo == modo]
        if sum(fila.correcta for fila in suyas) / len(suyas) < umbral:
            debajo.append(modo)
    return debajo
```

`dict.fromkeys` deja cada modo una sola vez, en el orden en que aparece, igual que en `resumen`. La comparación es `<`: un modo que queda justo en el umbral pasa.

**Comprueba:** `uv run pytest -q tests/test_evals.py`. Los dos primeros tests pasan y el tercero falla: `--umbral` todavía no existe, así que argparse se queja de un argumento desconocido y no del rango.

## Paso 3. La opción `--umbral`

En `main`, debajo del argumento `--por-categoria`:

```python
    parser.add_argument(
        "--umbral",
        type=float,
        help="Fracción mínima de respuestas correctas por modo, de 0 a 1. Debajo, sale con 1.",
    )
```

Y justo después de `args = parser.parse_args(argv)`:

```python
    if args.umbral is not None and not 0 <= args.umbral <= 1:
        parser.error("--umbral va de 0 a 1, por ejemplo 0.8.")
```

`parser.error` imprime el mensaje y sale con código 2, como cualquier error de argparse. Va antes de cargar el golden y de crear el cliente: un umbral mal escrito no debe gastar ni una llamada.

**Comprueba:** `uv run pytest -q tests/test_evals.py`. Pasan los tres.

## Paso 4. La puerta, al final de `main`

Justo antes del último `return 0` de `main`:

```python
    if args.umbral is not None:
        debajo = bajo_umbral(filas, args.umbral)
        if debajo:
            print(f"Puerta de calidad: no pasa ({', '.join(debajo)})", file=sys.stderr)
            return 1
        print(f"Puerta de calidad: pasa con {args.umbral:.0%}", file=sys.stderr)
```

Va después de guardar el JSONL de `--salida`: aunque la puerta no pase, el detalle queda guardado para revisarlo.

**Comprueba** la puerta completa del repo:

```bash
uv run ruff check . && uv run ruff format --check . && uv run pytest -q
```

## Paso 5. Pruébala con el agente

```bash
uv run scripts/evaluar.py --casos A01 A02 A08 --salida reports/lab13.jsonl --umbral 0.6
echo $?
```

Son 3 casos con el ReAct: unas 6 llamadas del agente y 3 del juez. Si el ReAct contesta bien 2 o 3 de los 3 (67% o más), sale `Puerta de calidad: pasa con 60%` y `echo $?` da `0`. En PowerShell, el código de salida está en `$LASTEXITCODE`.

Ahora la misma puerta, más estricta, sobre las filas que guardaste. No llama al modelo:

```bash
uv run scripts/evaluar.py --desde reports/lab13.jsonl --umbral 1.0
echo $?
```

Si una sola de las tres respuestas falló, sale `Puerta de calidad: no pasa (react)` y `echo $?` da `1`. Si las tres salieron bien, pasa también con `1.0`: prueba con otro caso del golden.

## Antes de la Clase 14

Lleva tu salida del paso 5. En la Clase 14 esta puerta entra a CI: el mismo comando corre antes de aceptar un cambio, y un código 1 lo detiene.
